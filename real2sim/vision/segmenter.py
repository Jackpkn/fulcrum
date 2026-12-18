"""Pixel-level segmentation adapters (MobileSAM ONNX and OpenCV GrabCut)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from real2sim.interfaces import PixelSegmenter

_SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_SAM_IMG_SIZE = 1024


def resolve_mobilesam_paths(model_dir: Path | None = None) -> tuple[Path, Path]:
    """Locates cached `PulpCut/mobilesam-onnx` encoder & quantized decoder ONNX graphs."""
    search_roots: list[Path] = []
    if model_dir is not None:
        search_roots.append(model_dir)
    else:
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--PulpCut--mobilesam-onnx" / "snapshots"
        if hf_hub.is_dir():
            search_roots.extend(sorted(p for p in hf_hub.iterdir() if p.is_dir()))

    for root in search_roots:
        enc = root / "mobilesam.encoder.onnx"
        dec_q = root / "mobilesam.decoder.quant.onnx"
        dec_f = root / "mobilesam.decoder.onnx"
        dec = dec_q if dec_q.is_file() else dec_f
        if enc.is_file() and dec.is_file():
            return enc, dec

    raise FileNotFoundError(
        "MobileSAM ONNX weights (`mobilesam.encoder.onnx` + `mobilesam.decoder*.onnx`) not found. "
        "Pass `model_dir` or cache `PulpCut/mobilesam-onnx` in HuggingFace hub cache."
    )


class MobileSamOnnxSegmenter(PixelSegmenter):
    """Fast box-prompted instance segmentation backed by MobileSAM ONNX Runtime."""

    def __init__(self, model_dir: Path | None = None, *, providers: Sequence[str] | None = None) -> None:
        import onnxruntime as ort

        enc_path, dec_path = resolve_mobilesam_paths(model_dir)
        avail = ort.get_available_providers()
        chosen = list(providers) if providers is not None else [p for p in ("CPUExecutionProvider",) if p in avail]
        if not chosen:
            chosen = avail
        self._encoder = ort.InferenceSession(str(enc_path), providers=chosen)
        self._decoder = ort.InferenceSession(str(dec_path), providers=chosen)

        self._enc_input = self._encoder.get_inputs()[0]
        self._enc_input_name = self._enc_input.name
        self._enc_out_name = self._encoder.get_outputs()[0].name
        self._dec_input_meta = {inp.name: inp for inp in self._decoder.get_inputs()}

    def segment_boxes(
        self,
        rgb: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
        if not boxes_xyxy:
            return []

        h, w = rgb.shape[:2]
        scale = float(_SAM_IMG_SIZE) / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        enc_shape = self._enc_input.shape
        enc_type = self._enc_input.type
        enc_dtype = np.uint8 if "uint8" in enc_type else np.float32
        if len(enc_shape) == 3 and (enc_shape[2] == 3 or enc_shape[0] != 3):
            # HxWx3 input (with in-graph preprocessing): pass scaled or original RGB matching static dims if fixed
            if isinstance(enc_shape[0], int) and isinstance(enc_shape[1], int):
                resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                padded = np.zeros((enc_shape[0], enc_shape[1], 3), dtype=enc_dtype)
                padded[:new_h, :new_w, :] = resized
                blob = padded
            else:
                blob = rgb.astype(enc_dtype)
        else:
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            normed = (resized - _SAM_MEAN) / _SAM_STD
            padded = np.zeros((_SAM_IMG_SIZE, _SAM_IMG_SIZE, 3), dtype=np.float32)
            padded[:new_h, :new_w, :] = normed
            chw = np.transpose(padded, (2, 0, 1))
            blob = chw if len(enc_shape) == 3 else chw[None, ...]

        embeddings = self._encoder.run([self._enc_out_name], {self._enc_input_name: blob})[0]
        mask_input_zero = np.zeros((1, 1, 256, 256), dtype=np.float32)
        has_mask_zero = np.array([0.0], dtype=np.float32)
        orig_sz_type = self._dec_input_meta["orig_im_size"].type
        orig_sz_dtype = np.int64 if "int64" in orig_sz_type else (np.int32 if "int32" in orig_sz_type else np.float32)
        orig_im_size = np.array([h, w], dtype=orig_sz_dtype)

        lbl_type = self._dec_input_meta["point_labels"].type
        lbl_dtype = np.int64 if "int64" in lbl_type else np.float32

        masks_out: list[np.ndarray] = []
        for x1, y1, x2, y2 in boxes_xyxy:
            bx1 = float(np.clip(x1, 0.0, w - 1.0))
            by1 = float(np.clip(y1, 0.0, h - 1.0))
            bx2 = float(np.clip(x2, 0.0, w - 1.0))
            by2 = float(np.clip(y2, 0.0, h - 1.0))
            bw = max(1.0, bx2 - bx1)
            bh = max(1.0, by2 - by1)

            # Combine box corners (labels 2, 3) with center & lower-body interior foreground points (label 1)
            # so transparent/wireframe objects do not collapse onto just their rim or bottle cap.
            px_pts = [
                (bx1, by1, 2),
                (bx2, by2, 3),
                (bx1 + 0.50 * bw, by1 + 0.52 * bh, 1),
                (bx1 + 0.50 * bw, by1 + 0.78 * bh, 1),
            ]
            point_coords = np.array([[[px * scale, py * scale] for px, py, _ in px_pts]], dtype=np.float32)
            point_labels = np.array([[lbl for _, _, lbl in px_pts]], dtype=lbl_dtype)

            feed = {
                "image_embeddings": embeddings.astype(np.float32),
                "point_coords": point_coords,
                "point_labels": point_labels,
                "mask_input": mask_input_zero,
                "has_mask_input": has_mask_zero,
                "orig_im_size": orig_im_size,
            }
            outputs = self._decoder.run(None, feed)
            raw_mask = outputs[0]
            mask_2d = np.squeeze(raw_mask)
            if mask_2d.ndim == 3:
                # Pick candidate mask whose bounding box best fills the detector's target box.
                best_idx = 0
                best_score = -1.0
                for cand_i in range(mask_2d.shape[0]):
                    cand = mask_2d[cand_i]
                    if cand.shape != (h, w):
                        cand = cv2.resize(cand.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                    bin_m = cand > 0.0
                    iou = _box_iou_with_mask(bin_m, bx1, by1, bx2, by2)
                    if iou > best_score:
                        best_score = iou
                        best_idx = cand_i
                mask_2d = mask_2d[best_idx]
            if mask_2d.shape != (h, w):
                mask_2d = cv2.resize(mask_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            final_mask = (mask_2d > 0.0).astype(bool)

            # Restrict mask strictly to a small margin around the detector box so stray background leaks are clipped.
            ix1 = max(0, int(math.floor(bx1 - 0.03 * bw)))
            iy1 = max(0, int(math.floor(by1 - 0.03 * bh)))
            ix2 = min(w, int(math.ceil(bx2 + 0.03 * bw)))
            iy2 = min(h, int(math.ceil(by2 + 0.03 * bh)))
            box_clip = np.zeros((h, w), dtype=bool)
            box_clip[iy1:iy2, ix1:ix2] = True
            final_mask &= box_clip
            masks_out.append(final_mask)
        return masks_out


def _box_iou_with_mask(mask: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
    if not np.any(mask):
        return 0.0
    ys, xs = np.where(mask)
    mx1, my1, mx2, my2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    ix1, iy1 = max(x1, mx1), max(y1, my1)
    ix2, iy2 = min(x2, mx2), min(y2, my2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (x2 - x1) * (y2 - y1))
    area_b = max(1.0, (mx2 - mx1) * (my2 - my1))
    return inter / max(1.0, area_a + area_b - inter)


class GrabCutSegmenter(PixelSegmenter):
    """Lightweight OpenCV GrabCut box-to-mask segmenter for offline or edge environments."""

    def __init__(self, iters: int = 3) -> None:
        self._iters = int(iters)

    def segment_boxes(
        self,
        rgb: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[np.ndarray]:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        masks_out: list[np.ndarray] = []
        for x1, y1, x2, y2 in boxes_xyxy:
            ix1 = max(0, min(w - 3, int(round(x1))))
            iy1 = max(0, min(h - 3, int(round(y1))))
            ix2 = max(ix1 + 2, min(w - 1, int(round(x2))))
            iy2 = max(iy1 + 2, min(h - 1, int(round(y2))))
            mask = np.zeros((h, w), dtype=np.uint8)
            bg_model = np.zeros((1, 65), dtype=np.float64)
            fg_model = np.zeros((1, 65), dtype=np.float64)
            rect = (ix1, iy1, ix2 - ix1, iy2 - iy1)
            try:
                cv2.grabCut(bgr, mask, rect, bg_model, fg_model, self._iters, cv2.GC_INIT_WITH_RECT)
                fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
            except cv2.error:
                fg = np.zeros((h, w), dtype=bool)
            if int(np.count_nonzero(fg)) < 16:
                fg = np.zeros((h, w), dtype=bool)
                fg[iy1:iy2, ix1:ix2] = True
            masks_out.append(fg)
        return masks_out
