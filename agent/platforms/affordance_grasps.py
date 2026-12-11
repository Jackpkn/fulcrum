"""Reusable 3D Non-Convex Grasp & Zero-Drop Placement Synthesizers.

Converts System 2 C-ABI 3D point-cloud affordances (`curved_spine`, `is_thin_plate` / `plate_lip`,
and spheroid rolling geometry) into verified 6-DoF `SO(3)` manipulation trajectories:
  1. Curved C-arc medial-spine waist grasp (`011_banana`, curved tools).
  2. Oblique `SO(3)` outer-bevel scoop pinch + concentric rim-offset compensation for wide thin
     plates (`029_plate`, shallow dishes wider than max parallel-jaw aperture).
  3. Zero-drop compliant touchdown & gentle jaw release for rolling spheroids (`017_orange`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from agent.platforms.rgbd_geometry import wrap_angle_rad


@dataclass(frozen=True)
class ObliquePlateScoopPlan:
    pre_scoop_xyz: np.ndarray
    grasp_xyz: np.ndarray
    lift_xyz: np.ndarray
    yaw_rad: float
    tilt_deg: float
    tilt_dir_rad: float
    rim_offset_xy: np.ndarray


def select_curved_spine_grasp(
    curved_spine: dict[str, Any],
    table_z: float,
    home_yaw: float,
) -> tuple[np.ndarray, float]:
    """Return `(spine_waist_xyz, jaw_yaw_rad)` from System 2's 3D medial-spine slice."""
    s_xyz = np.asarray(curved_spine["xyz"], dtype=np.float64).copy()
    s_xyz[2] = max(float(table_z) + 0.012, float(s_xyz[2]))
    raw_yaw = wrap_angle_rad(float(curved_spine["yaw_rad"]))
    alt_yaw = wrap_angle_rad(raw_yaw + math.pi)
    yaw = raw_yaw if abs(wrap_angle_rad(raw_yaw - home_yaw)) <= abs(wrap_angle_rad(alt_yaw - home_yaw)) else alt_yaw
    return s_xyz, yaw


def _build_scoop_plan_for_dir(
    center_xy: np.ndarray,
    r_outer: float,
    lip_top_z: float,
    table_z: float,
    tilt_deg: float,
    home_yaw: float,
    out_u: np.ndarray,
) -> ObliquePlateScoopPlan:
    u_in = -out_u
    tilt_dir_rad = math.atan2(float(u_in[1]), float(u_in[0]))
    raw_yaw = wrap_angle_rad(tilt_dir_rad)
    alt_yaw = wrap_angle_rad(tilt_dir_rad + math.pi)
    yaw_rad = raw_yaw if abs(wrap_angle_rad(raw_yaw - home_yaw)) <= abs(wrap_angle_rad(alt_yaw - home_yaw)) else alt_yaw

    tilt_rad_use = math.radians(tilt_deg)
    dz_lower = 0.0427 * math.sin(tilt_rad_use) - 0.0036 * math.cos(tilt_rad_use)
    z_ee_scoop = float(table_z) + 0.0144 + dz_lower
    z_ee_pre = z_ee_scoop + 0.0020
    bite_m = min(0.050, 0.39 * r_outer)
    r_ee_pre = r_outer + 0.025
    r_ee_scoop = max(0.035, r_outer - bite_m)

    pre_xy = center_xy + out_u * r_ee_pre
    grasp_xy = center_xy + out_u * r_ee_scoop
    rim_offset_xy = (grasp_xy - center_xy).copy()

    pre_scoop_xyz = np.array([pre_xy[0], pre_xy[1], z_ee_pre], dtype=np.float64)
    grasp_xyz = np.array([grasp_xy[0], grasp_xy[1], z_ee_scoop], dtype=np.float64)
    lift_xyz = np.array([grasp_xy[0], grasp_xy[1], max(lip_top_z + 0.19, float(table_z) + 0.212)], dtype=np.float64)
    return ObliquePlateScoopPlan(
        pre_scoop_xyz=pre_scoop_xyz,
        grasp_xyz=grasp_xyz,
        lift_xyz=lift_xyz,
        yaw_rad=yaw_rad,
        tilt_deg=tilt_deg,
        tilt_dir_rad=tilt_dir_rad,
        rim_offset_xy=rim_offset_xy,
    )


def rank_plate_scoop_candidates(
    center_xyz: np.ndarray,
    half_extents: list[float],
    table_z: float,
    plate_lip: dict[str, Any] | None,
    clusters: list[dict[str, Any]],
    arm_base_xyz: tuple[float, float, float],
    home_yaw: float,
    *,
    preferred_out_xy: list[float] | np.ndarray | None = None,
) -> list[ObliquePlateScoopPlan]:
    """Return all ergonomically valid `SO(3)` plate-scoop plans ranked by obstacle clearance."""
    cx, cy = float(center_xyz[0]), float(center_xyz[1])
    center_xy = np.array([cx, cy], dtype=np.float64)
    r_outer = 0.5 * (float(half_extents[0]) + float(half_extents[1]))
    lip_top_z = (
        float(plate_lip["xyz"][2])
        if plate_lip is not None and plate_lip.get("xyz") is not None
        else float(table_z) + 2.0 * float(half_extents[2])
    )
    raw_tilt_rad = float(plate_lip.get("tilt_rad", 0.39)) if plate_lip is not None else 0.39
    tilt_deg = float(np.clip(math.degrees(raw_tilt_rad), 22.2, 26.0))

    if preferred_out_xy is not None:
        v = np.asarray(preferred_out_xy, dtype=np.float64).reshape(-1)[:2]
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            return [_build_scoop_plan_for_dir(center_xy, r_outer, lip_top_z, table_z, tilt_deg, home_yaw, v / n)]

    sweet_xy = np.array([float(arm_base_xyz[0]) + 0.34, float(arm_base_xyz[1])], dtype=np.float64)
    to_sweet = np.array([sweet_xy[0] - cx, sweet_xy[1] - cy], dtype=np.float64)
    base_ang = math.atan2(float(to_sweet[1]), float(to_sweet[0])) if float(np.linalg.norm(to_sweet)) > 1e-4 else math.pi

    scored: list[tuple[float, ObliquePlateScoopPlan]] = []
    for k in range(24):
        ang = -math.pi + k * (2.0 * math.pi / 24.0)
        u_out = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        if float(u_out[0]) > -0.45:
            continue
        cand_tdir = math.atan2(-float(u_out[1]), -float(u_out[0]))
        c_raw = wrap_angle_rad(cand_tdir)
        c_alt = wrap_angle_rad(cand_tdir + math.pi)
        yaw_twist = min(abs(wrap_angle_rad(c_raw - home_yaw)), abs(wrap_angle_rad(c_alt - home_yaw)))
        if yaw_twist > math.radians(55.0):
            continue
        pre_cand_xy = center_xy + u_out * (r_outer + 0.025)
        if abs(float(pre_cand_xy[1])) > 0.248 or float(pre_cand_xy[0]) < float(arm_base_xyz[0]) + 0.21:
            continue
        # Check both lower-finger entry `pre_cand_xy` AND upper-wrist overhang `center_xy + u_out * (r_outer + 0.065)`!
        overhang_xy = center_xy + u_out * (r_outer + 0.065)
        min_clear = 1.0
        for cl in clusters:
            cxy = np.asarray(cl["centroid"][:2], dtype=np.float64)
            if float(np.linalg.norm(cxy - center_xy)) < max(0.65 * r_outer, 0.04):
                continue
            che = math.sqrt(max(1e-6, float(cl["half_extents"][0]) * float(cl["half_extents"][1])))
            tall_bonus = 0.025 if float(cl["half_extents"][2]) >= 0.055 else 0.0
            d_pre = float(np.linalg.norm(pre_cand_xy - cxy)) - che - tall_bonus
            d_ovh = float(np.linalg.norm(overhang_xy - cxy)) - che - tall_bonus
            min_clear = min(min_clear, d_pre, d_ovh)
        ang_pen = abs(wrap_angle_rad(ang - base_ang))
        y_span_pen = max(0.0, abs(float(u_out[1])) - 0.75) * 0.25 + max(0.0, 0.30 - abs(float(u_out[1]))) * 0.15
        score = min(min_clear, 0.11) - 0.055 * ang_pen - y_span_pen
        scored.append((score, _build_scoop_plan_for_dir(center_xy, r_outer, lip_top_z, table_z, tilt_deg, home_yaw, u_out)))

    if not scored:
        fallback_u = np.array([math.cos(base_ang), math.sin(base_ang)], dtype=np.float64)
        return [_build_scoop_plan_for_dir(center_xy, r_outer, lip_top_z, table_z, tilt_deg, home_yaw, fallback_u)]

    scored.sort(key=lambda item: item[0], reverse=True)
    return [plan for _, plan in scored]


def select_plate_scoop_pose(
    center_xyz: np.ndarray,
    half_extents: list[float],
    table_z: float,
    plate_lip: dict[str, Any] | None,
    clusters: list[dict[str, Any]],
    arm_base_xyz: tuple[float, float, float],
    home_yaw: float,
) -> ObliquePlateScoopPlan:
    """Synthesize the top-ranked obstacle-clear oblique `SO(3)` scoop-pinch onto a wide thin plate."""
    return rank_plate_scoop_candidates(
        center_xyz, half_extents, table_z, plate_lip, clusters, arm_base_xyz, home_yaw
    )[0]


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
