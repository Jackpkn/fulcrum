"""Reusable 3D Non-Convex Grasp & Zero-Drop Placement Synthesizers.

Converts System 2 C-ABI 3D point-cloud affordances (`curved_spine`, `is_thin_plate` / `plate_lip`,
and spheroid rolling geometry) into verified 6-DoF `SO(3)` manipulation trajectories:
  1. Curved C-arc medial-spine waist grasp (`011_banana`, curved tools).
  2. Held-plate hover correction for wide thin plates (the scoop itself runs in Rust).
  3. Zero-drop compliant touchdown & gentle jaw release for rolling spheroids (`017_orange`).
"""

from __future__ import annotations

from typing import Any

import numpy as np



def compute_held_plate_hover_correction_xy(
    clusters: list[dict[str, Any]],
    ee_pos: np.ndarray,
    target_center_xy: np.ndarray,
    table_z: float,
) -> np.ndarray:
    """Measure the live held plate's elevated 3D RGB-D centroid at hover (after robot-capsule
    masking) and return a bounded XY centering correction onto `target_center_xy`.
    """
    best_xy: np.ndarray | None = None
    best_score = -1e9
    for cl in clusters:
        c = np.asarray(cl["centroid"], dtype=np.float64)
        he = cl["half_extents"]
        max_r = max(float(he[0]), float(he[1]))
        # Elevated well above tabletop dishes/fruit (`table_z + 52 mm`), wide dish span, near gripper.
        if float(c[2]) < float(table_z) + 0.052 or max_r < 0.055:
            continue
        d_ee = float(np.linalg.norm(c[:2] - ee_pos[:2]))
        if d_ee > 0.18:
            continue
        score = max_r + 0.35 * float(c[2] - table_z) - 0.25 * d_ee
        if score > best_score:
            best_score = score
            best_xy = c[:2].copy()
    if best_xy is None:
        return np.zeros(2, dtype=np.float64)
    raw_corr = np.asarray(target_center_xy[:2], dtype=np.float64) - best_xy
    mag = float(np.linalg.norm(raw_corr))
    if mag > 0.052:
        raw_corr = raw_corr * (0.052 / mag)
    return raw_corr


def is_rolling_spheroid(half_extents: list[float]) -> bool:
    """Detect compact rolling spheroids (`017_orange`, lemon, apple, ball) from 3D half-extents."""
    hx, hy, hz = (max(float(v), 1e-4) for v in half_extents[:3])
    max_xy = max(hx, hy)
    min_xy = min(hx, hy)
    return (max_xy / min_xy) <= 1.28 and (2.0 * max_xy) <= 0.098 and (0.52 <= (hz / max_xy) <= 1.45)
