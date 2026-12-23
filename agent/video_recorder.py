"""Streaming H.264 MP4 video recorder and live-preview frame publisher.

Pipes raw RGB24 frames directly into `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) with
minimal memory footprint and zero stdout noise (safe inside stdio MCP servers). Optionally
publishes atomic JPEG snapshots for an external desktop live-preview window.
"""

from __future__ import annotations

import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def compose_side_by_side(main_rgb: np.ndarray, wrist_rgb: np.ndarray) -> np.ndarray:
    """Compose `agentview` (left) and `wrist_cam` (right) into one crisp frame."""
    h, w, _ = main_rgb.shape
    if wrist_rgb.shape[:2] != (h, w):
        wrist_img = Image.fromarray(wrist_rgb).resize((w, h), Image.Resampling.BILINEAR)
        wrist_arr = np.asarray(wrist_img, dtype=np.uint8)
    else:
        wrist_arr = wrist_rgb
    divider = np.full((h, 2, 3), 24, dtype=np.uint8)
    out = np.concatenate([main_rgb, divider, wrist_arr], axis=1)
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    _draw_pill(draw, 8, h - 22, "AGENTVIEW", bg=(18, 22, 28), fg=(235, 240, 246))
    _draw_pill(draw, w + 10, h - 22, "WRIST CAM", bg=(18, 22, 28), fg=(235, 240, 246))
    return np.asarray(img, dtype=np.uint8)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
) -> None:
    tw = 6 * len(text) + 10
    draw.rectangle([x, y, x + tw, y + 16], fill=bg)
    draw.text((x + 5, y + 3), text, fill=fg)


def stamp_hud(
    rgb: np.ndarray,
    *,
    title: str = "",
    subtitle: str = "",
    badge: str = "",
    badge_ok: bool | None = None,
) -> np.ndarray:
    """Overlay a clean top HUD banner onto an RGB frame without obscuring the workspace."""
    if not (title or subtitle or badge):
        return rgb
    h, w, _ = rgb.shape
    bar_h = 34 if subtitle else 22
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h, :, :] = (16, 20, 26)
    canvas[bar_h:, :, :] = rgb
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    if title:
        draw.text((8, 4), title[: max(20, (w - 110) // 6)], fill=(242, 246, 250))
    if subtitle:
        draw.text((8, 18), subtitle[: max(20, (w - 110) // 6)], fill=(162, 176, 192))
    if badge:
        if badge_ok is True:
            bg, fg = (18, 128, 64), (255, 255, 255)
        elif badge_ok is False:
            bg, fg = (176, 44, 44), (255, 255, 255)
        else:
            bg, fg = (44, 92, 168), (255, 255, 255)
        bw = 6 * len(badge) + 12
        _draw_pill(draw, max(4, w - bw - 6), 4, badge, bg=bg, fg=fg)
    return np.asarray(img, dtype=np.uint8)


class StreamingMp4Recorder:
    """Async streaming H.264 MP4 video recorder (background HUD/encode thread + throttled preview)."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        fps: int = 20,
        live_preview_path: str | Path | None = None,
        preview_hz: float = 6.0,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.live_preview_path = Path(live_preview_path) if live_preview_path else None
        self._preview_interval = 1.0 / max(1.0, float(preview_hz))
        self._last_preview_t = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._size: tuple[int, int] | None = None
        self.frame_count = 0
        self._queue: queue.Queue[tuple[np.ndarray, str, str, str, bool | None] | None] = queue.Queue(maxsize=64)
        self._error: BaseException | None = None
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def _ensure_started(self, width: int, height: int) -> None:
        if self._proc is not None:
            return
        # libx264 yuv420p requires even dimensions.
        ew = width - (width % 2)
        eh = height - (height % 2)
        self._size = (ew, eh)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("`ffmpeg` not found in PATH; install ffmpeg to record MP4 videos.")
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{ew}x{eh}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-crf",
            "21",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # Lets Python use posix_spawn: forking here deadlocks if the main thread is inside BLAS.
            close_fds=False,
        )

    def _run_worker(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                rgb, title, subtitle, badge, badge_ok = item
                frame = stamp_hud(rgb, title=title, subtitle=subtitle, badge=badge, badge_ok=badge_ok)
                h, w, _ = frame.shape
                self._ensure_started(w, h)
                assert self._size is not None and self._proc is not None and self._proc.stdin is not None
                ew, eh = self._size
                if (w, h) != (ew, eh):
                    frame = frame[:eh, :ew, :]
                frame = np.ascontiguousarray(frame, dtype=np.uint8)
                self._proc.stdin.write(frame.tobytes())
                self.frame_count += 1
                if self.live_preview_path is not None:
                    now = time.monotonic()
                    if (now - self._last_preview_t) >= self._preview_interval or badge == "PASS":
                        self._last_preview_t = now
                        tmp = self.live_preview_path.with_suffix(".tmp.jpg")
                        Image.fromarray(frame).save(tmp, format="JPEG", quality=85)
                        os.replace(tmp, self.live_preview_path)
        except BaseException as exc:
            self._error = exc

    def write_frame(
        self,
        rgb: np.ndarray,
        *,
        title: str = "",
        subtitle: str = "",
        badge: str = "",
        badge_ok: bool | None = None,
    ) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put((rgb, title, subtitle, badge, badge_ok))

    def close(self) -> dict[str, Any]:
        if self._worker.is_alive():
            self._queue.put(None)
            self._worker.join(timeout=30.0)
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                self._proc.wait(timeout=15)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
        if self._error is not None:
            raise self._error
        return {
            "path": str(self.output_path),
            "frames": self.frame_count,
            "fps": self.fps,
            "exists": self.output_path.is_file(),
            "bytes": self.output_path.stat().st_size if self.output_path.is_file() else 0,
        }
