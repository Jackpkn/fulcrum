"""Closed-loop wrist-camera 3D depth visual servoing & spiral contact-insertion helpers.

Uses live `wrist_cam` calibrated metric depth (subtracting the robot's own fingers via C11/NEON
`extract_multiview_clusters`) right before grasp descent to eliminate millimeter perspective /
calibration errors from distant overhead views, with strict displacement bounds and zero drift
when no unambiguous foreground target sits inside the jaw corridor.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile


def compute_wrist_servo_xy_correction(
    rgbd: NativeRgbdPerception,
    wrist_frame: RgbdFrame,
    profile: RobotProfile,
    *,
    expected_xyz: np.ndarray,
    cur_arm_caps: np.ndarray,
    use_rim: bool = False,
    corridor_radius_m: float = 0.042,
    max_correction_m: float = 0.022,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a bounded XY centering correction `[dx, dy]` from live `wrist_cam` metric depth.

    Disabled automatically for offset `rim` grasps (where target is an eccentric rim edge rather
    than object centroid). Never invents an offset if the jaw corridor is empty or ambiguous.
    """
    if use_rim:
        return np.zeros(2, dtype=np.float64), {"applied": False, "reason": "rim_grasp"}

    _, clusters = rgbd.extract_multiview_clusters(
        [wrist_frame],
        profile,
        cur_arm_caps=cur_arm_caps,
        stride_px=2,
        voxel_size_m=0.006,
        robot_pad_m=0.016,
    )
    if not clusters:
        return np.zeros(2, dtype=np.float64), {"applied": False, "reason": "no_wrist_cluster"}

    exp_xy = np.asarray(expected_xyz[:2], dtype=np.float64)
    best_cl: dict[str, Any] | None = None
    best_d = corridor_radius_m
    for cl in clusters:
        if int(cl.get("point_count", 0)) < 14:
            continue
        c_xy = np.asarray(cl["centroid"][:2], dtype=np.float64)
        d = float(np.linalg.norm(c_xy - exp_xy))
        if d < best_d:
            best_d = d
            best_cl = cl

    if best_cl is None:
        return np.zeros(2, dtype=np.float64), {"applied": False, "reason": "outside_corridor"}

    # If the object is a deformable sheet with a detected wrinkle ridge inside the corridor,
    # servo directly onto the raised fabric ridge peak!
    target_xy = np.asarray(best_cl["centroid"][:2], dtype=np.float64)
    if best_cl.get("deformable_ridge"):
        r_xy = np.asarray(best_cl["deformable_ridge"]["xyz"][:2], dtype=np.float64)
        if float(np.linalg.norm(r_xy - exp_xy)) <= corridor_radius_m:
            target_xy = r_xy

    delta = target_xy - exp_xy
    mag = float(np.linalg.norm(delta))
    if mag < 0.0015:
        return np.zeros(2, dtype=np.float64), {"applied": False, "reason": "already_centered", "err_m": round(mag, 4)}
    if mag > max_correction_m:
        delta = delta * (max_correction_m / mag)
    return delta, {
        "applied": True,
        "dx_m": round(float(delta[0]), 4),
        "dy_m": round(float(delta[1]), 4),
        "raw_err_m": round(mag, 4),
    }


def spiral_insertion_offsets(radii_m: tuple[float, ...] = (0.0045, 0.009)) -> list[np.ndarray]:
    """Deterministic 2D spiral micro-search offsets for clearing tight receptacle divider lips."""
    offsets: list[np.ndarray] = []
    for rad in radii_m:
        for k in range(4):
            ang = k * (0.5 * math.pi) + (0.25 * math.pi if rad > 0.006 else 0.0)
            offsets.append(np.array([rad * math.cos(ang), rad * math.sin(ang)], dtype=np.float64))
    return offsets
