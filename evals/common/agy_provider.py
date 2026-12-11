"""Persistent Antigravity CLI (`agy`) multimodal VLM provider for Fulcrum.

Drives any model exposed by `agy models` (e.g. `gemini-4-neon-medium`, `gemini-4-neon-low`,
`claude-opus-5-5-medium`) over a single persistent `agy --input-format stream-json
--output-format stream-json` process per episode to avoid per-turn cold-start overhead
and preserve prompt caching. Zero silent fallbacks: raises explicitly on CLI or JSON errors.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

from PIL import Image, ImageDraw

from evals.common.providers import VLMProvider


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a strict JSON object from model output (raw JSON or single ```json fenced block)."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty response text from Antigravity CLI")
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    elif "```json" in text:
        start = text.find("```json") + len("```json")
        end = text.find("```", start)
        if end > start:
            text = text[start:end].strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from Antigravity CLI, got {type(parsed).__name__}")
    return parsed


class AntigravityCliProvider(VLMProvider):
    """Persistent `agy` stream-json provider supporting multi-image turns via native `read_file`."""

    def __init__(
        self,
        *,
        model: str | None = None,
        agy_bin: str | None = None,
        turn_timeout_s: float = 120.0,
    ) -> None:
        self.model = model or os.environ.get("AGY_MODEL", "gemini-4-neon-low")
        resolved = agy_bin or shutil.which("agy")
        if not resolved:
            raise RuntimeError("`agy` CLI not found on PATH. Install Antigravity CLI before using backend='agy'.")
        self._agy_bin = resolved
        self._turn_timeout_s = float(turn_timeout_s)
        self.last_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        self._lock = threading.Lock()
        self._frame_dir: Path | None = None
        self._stderr_fh: Any = None
        self._stderr_path: Path | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._turn_idx = 0
        self._new_episode = False

    @property
    def name(self) -> str:
        return f"agy:{self.model}"

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._close_unlocked()
        self._frame_dir = Path(tempfile.mkdtemp(prefix="fulcrum_agy_"))
        self._stderr_path = self._frame_dir / "agy_stderr.log"
        self._stderr_fh = self._stderr_path.open("w+", encoding="utf-8")
        self._turn_idx = 0
        self._new_episode = False
        cmd = [
            self._agy_bin,
            "--model",
            self.model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--dangerously-skip-permissions",
            "--add-dir",
            str(self._frame_dir),
            "--print-timeout",
            f"{int(max(15.0, self._turn_timeout_s))}s",
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self._frame_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            text=True,
            bufsize=1,
        )

    def reset_session(self) -> None:
        """Mark a clean episode boundary while keeping the warm `agy` process alive (no cold reboot)."""
        with self._lock:
            self._new_episode = True

    def _close_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None
        self._stderr_path = None
        if self._frame_dir is not None and self._frame_dir.exists():
            shutil.rmtree(self._frame_dir, ignore_errors=True)
            self._frame_dir = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _write_turn_images(self, images_b64: list[tuple[str, str]] | None) -> list[tuple[str, Path]]:
        assert self._frame_dir is not None
        self._turn_idx += 1
        if not images_b64:
            return []
        if len(images_b64) == 1:
            lbl, b64 = images_b64[0]
            safe_lbl = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in lbl)
            img_path = self._frame_dir / f"t{self._turn_idx:03d}_{safe_lbl}.png"
            img_path.write_bytes(base64.b64decode(b64))
            return [(lbl, img_path)]

        # Stitch multi-camera views side-by-side into one full-resolution PNG so `agy` reads all
        # cameras in a single `read_file` call instead of paying extra sequential tool turns.
        decoded: list[tuple[str, Image.Image]] = []
        for lbl, b64 in images_b64:
            im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            decoded.append((lbl, im))
        header_h = 22
        total_w = sum(im.width for _, im in decoded)
        max_h = max(im.height for _, im in decoded)
        canvas = Image.new("RGB", (total_w, max_h + header_h), (18, 22, 28))
        draw = ImageDraw.Draw(canvas)
        x_off = 0
        labels: list[str] = []
        for lbl, im in decoded:
            draw.text((x_off + 8, 5), lbl, fill=(240, 244, 248))
            canvas.paste(im, (x_off, header_h))
            x_off += im.width
            labels.append(lbl)
        img_path = self._frame_dir / f"t{self._turn_idx:03d}_views.png"
        canvas.save(img_path, format="PNG")
        return [(" | ".join(labels) + " (left-to-right)", img_path)]

    def _read_result_event(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        deadline = time.monotonic() + self._turn_timeout_s + 15.0
        fd = self._proc.stdout.fileno()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                self._close_unlocked()
                raise TimeoutError(f"Antigravity CLI exceeded {self._turn_timeout_s:.0f}s turn deadline")
            ready, _, _ = select.select([fd], [], [], min(rem, 2.0))
            if not ready:
                if self._proc.poll() is not None:
                    err = ""
                    if self._stderr_path is not None and self._stderr_path.exists():
                        err = self._stderr_path.read_text(encoding="utf-8", errors="replace")[-600:]
                    rc = self._proc.poll()
                    self._close_unlocked()
                    raise RuntimeError(f"Antigravity CLI exited prematurely (rc={rc}): {err}")
                continue
            line = self._proc.stdout.readline()
            if not line:
                err = ""
                if self._stderr_path is not None and self._stderr_path.exists():
                    err = self._stderr_path.read_text(encoding="utf-8", errors="replace")[-600:]
                rc = self._proc.poll()
                self._close_unlocked()
                raise RuntimeError(f"Antigravity CLI exited prematurely (rc={rc}): {err}")
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if evt.get("event") == "result":
                return evt.get("result") or {}
            if evt.get("event") == "error":
                raise RuntimeError(f"Antigravity CLI error event: {evt}")

    def decide_tool_call(
        self,
        system_prompt: str,
        world_state: dict[str, Any],
        user_goal: str,
        images_b64: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    self._ensure_started()
                    assert self._proc is not None and self._proc.stdin is not None
                    saved_imgs = self._write_turn_images(images_b64)

                    sections: list[str] = []
                    if self._turn_idx == 1:
                        sections.append(f"SYSTEM INSTRUCTIONS:\n{system_prompt}")
                    elif self._new_episode:
                        sections.append(
                            "=== NEW INDEPENDENT EPISODE ===\n"
                            "Ignore all object tags, positions, cluster IDs, and reports from any earlier episode. "
                            "Ground strictly in the new camera frame and WORLD SNAPSHOT below."
                        )
                    self._new_episode = False
                    if saved_imgs:
                        img_lines = "\n".join(f"- {lbl}: {path}" for lbl, path in saved_imgs)
                        sections.append(
                            "LIVE CAMERA FRAMES FOR THIS TURN (inspect the listed image file once using `read_file` "
                            "before planning; do NOT call any other tools):\n" + img_lines
                        )
                    sections.append(
                        f"TASK GOAL: {user_goal}\n\nWORLD SNAPSHOT:\n"
                        + json.dumps(world_state, ensure_ascii=False)
                    )
                    sections.append(
                        "Reply ONLY with a single raw JSON object matching the schema in SYSTEM INSTRUCTIONS "
                        "(no markdown fences, no commentary)."
                    )
                    msg = {"event": "user", "message": {"content": "\n\n".join(sections)}}
                    self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
                    self._proc.stdin.flush()

                    result_evt = self._read_result_event()
                    finished_reason = str(result_evt.get("finished_reason", ""))
                    if finished_reason == "print_timeout":
                        raise TimeoutError(f"Antigravity CLI reported print_timeout: {result_evt}")
                    if not result_evt or result_evt.get("status") != "SUCCESS":
                        raise RuntimeError(f"Antigravity CLI turn failed: {result_evt}")

                    usage = result_evt.get("usage") or {}
                    in_t = int(usage.get("input_tokens", 0))
                    out_t = int(usage.get("output_tokens", 0)) + int(usage.get("thinking_tokens", 0))
                    self.last_usage = {
                        "input_tokens": in_t,
                        "output_tokens": out_t,
                        "total_tokens": int(usage.get("total_tokens", in_t + out_t)),
                    }
                    return extract_json_object(str(result_evt.get("response", "")))
                except (TimeoutError, RuntimeError, ValueError) as exc:
                    last_exc = exc
                    self._close_unlocked()
                    if attempt == 0:
                        time.sleep(2.0)
                        continue
                    raise
            raise last_exc if last_exc is not None else RuntimeError("Antigravity CLI request failed")
