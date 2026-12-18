"""Open-vocabulary 2D bounding-box detector backed by cached `IDEA-Research/grounding-dino-tiny`."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
from typing import Sequence

import numpy as np
from PIL import Image
import torch

from real2sim.interfaces import BoxDetector, DetectedBox2D


def resolve_grounding_dino_dir(model_dir: Path | None = None) -> Path:
    """Locates local HuggingFace snapshot for `IDEA-Research/grounding-dino-tiny`."""
    if model_dir is not None:
        if model_dir.is_dir():
            return model_dir
        raise FileNotFoundError(f"GroundingDINO directory not found: {model_dir}")
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--IDEA-Research--grounding-dino-tiny" / "snapshots"
    if hf_hub.is_dir():
        snaps = sorted(p for p in hf_hub.iterdir() if p.is_dir() and (p / "config.json").is_file())
        if snaps:
            return snaps[0]
    raise FileNotFoundError(
        "Local cache for `IDEA-Research/grounding-dino-tiny` not found in ~/.cache/huggingface/hub."
    )


class GroundingDinoBoxDetector(BoxDetector):
    """Produces pixel-tight 2D boxes so SAM masks capture full object silhouettes top-to-bottom."""

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        box_threshold: float = 0.14,
        text_threshold: float = 0.14,
    ) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        resolved = resolve_grounding_dino_dir(model_dir)
        self._processor = AutoProcessor.from_pretrained(str(resolved), local_files_only=True)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(resolved), local_files_only=True
        )
        self._model.eval()
        self._box_threshold = float(box_threshold)
        self._text_threshold = float(text_threshold)

        sig = inspect.signature(self._processor.post_process_grounded_object_detection)
        self._thresh_kwarg = "threshold" if "threshold" in sig.parameters else "box_threshold"

    def detect_boxes(
        self,
        rgb: np.ndarray,
        queries: Sequence[str],
    ) -> list[DetectedBox2D]:
        clean_queries = []
        seen = set()
        for q in queries:
            norm = re.sub(r"[^a-z0-9 ]+", " ", q.lower()).strip()
            if norm and norm not in seen:
                seen.add(norm)
                clean_queries.append(norm)
        if not clean_queries:
            return []

        h, w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb, mode="RGB")
        prompt = ". ".join(clean_queries) + "."
        inputs = self._processor(images=pil_img, text=prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)

        kwargs = {
            self._thresh_kwarg: self._box_threshold,
            "text_threshold": self._text_threshold,
            "target_sizes": [(h, w)],
        }
        result = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            **kwargs,
        )[0]

        labels = result.get("text_labels") or result.get("labels") or []
        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()

        out: list[DetectedBox2D] = []
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = (float(v) for v in box)
            nx1 = max(0.0, min(1.0, x1 / float(w)))
            ny1 = max(0.0, min(1.0, y1 / float(h)))
            nx2 = max(0.0, min(1.0, x2 / float(w)))
            ny2 = max(0.0, min(1.0, y2 / float(h)))
            if nx2 > nx1 and ny2 > ny1:
                out.append(DetectedBox2D(label=str(label).strip().lower(), score=float(score), box_norm_xyxy=(nx1, ny1, nx2, ny2)))
        return out


def match_detected_box(
    *,
    query: str,
    category: str,
    vlm_box_norm: tuple[float, float, float, float] | None,
    detections: Sequence[DetectedBox2D],
    used_indices: set[int],
    parent_box_norm: tuple[float, float, float, float] | None = None,
) -> tuple[int, tuple[float, float, float, float]] | None:
    """Pairs one VLM object with the best GroundingDINO detection using label + proximity + containment."""
    q_tokens = set(re.findall(r"[a-z0-9]+", f"{query} {category}".lower()))
    best_idx: int | None = None
    best_score = -1e9

    for idx, det in enumerate(detections):
        if idx in used_indices:
            continue
        d_tokens = set(re.findall(r"[a-z0-9]+", det.label))
        overlap = len(q_tokens & d_tokens)
        if overlap == 0 and not any(t in det.label or det.label in t for t in q_tokens if len(t) >= 3):
            continue

        dcx = 0.5 * (det.box_norm_xyxy[0] + det.box_norm_xyxy[2])
        dcy = 0.5 * (det.box_norm_xyxy[1] + det.box_norm_xyxy[3])

        spatial_bonus = 0.0
        if vlm_box_norm is not None:
            vcx = 0.5 * (vlm_box_norm[0] + vlm_box_norm[2])
            vcy = 0.5 * (vlm_box_norm[1] + vlm_box_norm[3])
            if abs(vcx - dcx) > 0.22:
                continue
            dist = ((vcx - dcx) ** 2 + 0.35 * (vcy - dcy) ** 2) ** 0.5
            spatial_bonus = max(0.0, 2.0 - 4.0 * dist)

        contain_bonus = 0.0
        if parent_box_norm is not None:
            px1, py1, px2, py2 = parent_box_norm
            inside = (px1 <= dcx <= px2) and (py1 <= dcy <= py2)
            contain_bonus = 3.0 if inside else -3.0

        total = 2.0 * float(overlap) + det.score + spatial_bonus + contain_bonus
        if total > best_score:
            best_score = total
            best_idx = idx

    if best_idx is None:
        return None
    return best_idx, detections[best_idx].box_norm_xyxy


def concise_detection_queries(queries_and_categories: Sequence[tuple[str, str]]) -> list[str]:
    """Extracts crisp 1-2 word visual nouns for GroundingDINO without diluting BERT text attention."""
    nouns: list[str] = []
    seen: set[str] = set()
    keywords = (
        ("bottle", "bottle"),
        ("mug", "mug"),
        ("cup", "cup"),
        ("basket", "basket"),
        ("jar", "jar"),
        ("soda can", "soda can"),
        ("can", "can"),
        ("control box", "control box"),
        ("box", "box"),
        ("bowl", "bowl"),
        ("plate", "plate"),
        ("drawer", "drawer"),
    )
    for query, category in queries_and_categories:
        text = re.sub(r"[_-]+", " ", f"{query} {category}".lower())
        matched_any = False
        for kw, label in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", text):
                matched_any = True
                if label not in seen:
                    seen.add(label)
                    nouns.append(label)
        if not matched_any:
            short = " ".join(re.findall(r"[a-z0-9]+", query.lower())[-2:])
            if short and short not in seen:
                seen.add(short)
                nouns.append(short)
    return nouns
