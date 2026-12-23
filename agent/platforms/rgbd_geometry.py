"""Calibrated RGB-D projection, pixel-to-3D unprojection (Eq. 7), and Set-of-Mark overlays."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from agent.platforms.base import RgbdFrame


def linearize_opengl_depth(depth_buf: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    """Convert normalized MuJoCo/robosuite OpenGL depth buffer [0, 1] into metric Z-depth (m)."""
    d = np.asarray(depth_buf, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    denom = np.maximum(1.0 - d * (1.0 - znear / max(zfar, 1e-6)), 1e-6)
    return (znear / denom).astype(np.float32)


def project_point_to_frame(frame: RgbdFrame, pt: list[float]) -> tuple[int, int] | None:
    """Project a 3D world point into calibrated camera pixels `(u, v)`."""
    h, w = frame.rgb.shape[:2]
    cam_pos = np.asarray(frame.cam_pos, dtype=np.float64)
    cam_mat = np.asarray(frame.cam_rot, dtype=np.float64).reshape(3, 3)
    p_cam = cam_mat.T @ (np.asarray(pt, dtype=np.float64) - cam_pos)
    depth = -float(p_cam[2])
    if depth <= 0.05:
        return None
    u = int(round(frame.cx + frame.fx * (float(p_cam[0]) / depth)))
    v = int(round(frame.cy - frame.fy * (float(p_cam[1]) / depth)))
    if 4 <= u < w - 4 and 4 <= v < h - 4:
        return (u, v)
    return None


def unproject_pixel_3d(
    frame: RgbdFrame,
    u: float,
    v: float,
    *,
    patch_radius: int = 2,
) -> dict[str, Any] | None:
    """Unproject pixel `(u, v)` to world 3D `[x, y, z]` via calibrated pinhole + median depth."""
    h, w = frame.depth_m.shape[:2]
    ui = int(round(u))
    vi = int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return None
    r = max(0, int(patch_radius))
    patch = frame.depth_m[max(0, vi - r) : min(h, vi + r + 1), max(0, ui - r) : min(w, ui + r + 1)]
    valid = patch[(patch > 0.05) & (patch < 5.0) & np.isfinite(patch)]
    if valid.size == 0:
        return None
    depth = float(np.median(valid))
    x_cam = (float(u) - frame.cx) / frame.fx * depth
    y_cam = (frame.cy - float(v)) / frame.fy * depth
    z_cam = frame.z_sign * depth
    cam_pos = np.asarray(frame.cam_pos, dtype=np.float64)
    cam_mat = np.asarray(frame.cam_rot, dtype=np.float64).reshape(3, 3)
    p_world = cam_mat @ np.array([x_cam, y_cam, z_cam], dtype=np.float64) + cam_pos
    return {
        "pixel_uv": [int(ui), int(vi)],
        "depth_m": round(depth, 4),
        "world_xyz": [round(float(c), 4) for c in p_world],
    }


def wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _axis_angle_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix for unit `axis` and `angle_rad`."""
    n = float(np.linalg.norm(axis))
    if n < 1e-8 or abs(angle_rad) < 1e-8:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = (axis / n).tolist()
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    v = 1.0 - c
    return np.array(
        [
            [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
            [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
            [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
        ],
        dtype=np.float64,
    )


def build_ee_rot(yaw_rad: float, tilt_deg: float = 0.0, tilt_dir_rad: float = 0.0) -> np.ndarray:
    """Construct desired world-frame EE rotation matrix for `(yaw_rad, tilt_deg, tilt_dir_rad)`.

    `tilt_deg = 0` points straight down (`-Z`); `tilt_deg = 90` points horizontally along `tilt_dir_rad`.
    """
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    r_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_down = np.diag([1.0, -1.0, -1.0])
    r_base = r_z @ r_down
    if abs(tilt_deg) < 1e-3:
        return r_base
    # Axis k = [0, 0, -1] x [cos(dir), sin(dir), 0] = [sin(dir), -cos(dir), 0].
    k = np.array([math.sin(tilt_dir_rad), -math.cos(tilt_dir_rad), 0.0], dtype=np.float64)
    r_tilt = _axis_angle_mat(k, math.radians(float(np.clip(tilt_deg, 0.0, 95.0))))
    return r_tilt @ r_base


def so3_rot_error(r_des: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """World-frame axis-angle rotation error vector `omega` steering `r_cur -> r_des`."""
    r_err = r_des @ r_cur.T
    tr = float(np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(tr)
    vee = 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )
    s = math.sin(angle)
    if angle < 1e-4 or abs(s) < 1e-4:
        return vee
    return vee * (angle / s)


def draw_som_overlay(
    frame: RgbdFrame,
    clusters: list[dict[str, Any]],
    tags: dict[str, dict[str, Any]],
    *,
    draw_ruler: bool = True,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Render non-occluding offset Set-of-Mark badges and subtle pixel coordinate ruler ticks."""
    img = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(img)
    h, w = frame.rgb.shape[:2]

    if draw_ruler:
        for u in range(64, w, 64):
            draw.line([u, 0, u, 7], fill=(255, 255, 255), width=2)
            draw.line([u, 0, u, 7], fill=(20, 24, 30), width=1)
            draw.rectangle([u - 11, 8, u + 12, 18], fill=(20, 24, 30))
            draw.text((u - 9, 9), str(u), fill=(240, 244, 248))
        for v in range(64, h, 64):
            draw.line([0, v, 7, v], fill=(255, 255, 255), width=2)
            draw.line([0, v, 7, v], fill=(20, 24, 30), width=1)
            draw.rectangle([8, v - 5, 31, v + 5], fill=(20, 24, 30))
            draw.text((10, v - 4), str(v), fill=(240, 244, 248))

    projected: list[dict[str, Any]] = []
    for cl in clusters:
        cid = cl["cluster_id"]
        tag = None
        for lbl, meta in tags.items():
            if float(np.linalg.norm(np.asarray(meta["pos_world"]) - np.asarray(cl["centroid"]))) < 0.045:
                tag = lbl
                break
        badge = f"[{cid}:{tag}]" if tag else f"[{cid}]"
        uv = project_point_to_frame(frame, cl["centroid"])
        if uv is not None:
            u, v = uv
            accent = (18, 138, 68) if tag else (20, 24, 30)
            draw.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 255, 255), width=2)
            draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=accent)
            by = max(22, v - 18)
            draw.line([u, v - 3, u, by + 7], fill=(255, 255, 255), width=2)
            draw.line([u, v - 3, u, by + 7], fill=accent, width=1)
            box_w = 6 * len(badge) + 8
            bx0 = max(34, min(w - box_w - 2, u - box_w // 2))
            draw.rectangle([bx0, by - 7, bx0 + box_w, by + 7], fill=(255, 255, 255), outline=accent, width=1)
            draw.text((bx0 + 4, by - 5), badge, fill=accent)
        projected.append(
            {
                "cluster_id": cid,
                "tagged_label": tag,
                "pixel_uv": list(uv) if uv is not None else None,
                "centroid": cl["centroid"],
                "half_extents": cl["half_extents"],
            }
        )
    return img, projected


def pixel_footprint_m(frame: RgbdFrame, xyz: Any) -> float:
    """Spacing of depth samples on a surface at `xyz`: range over focal length (one pixel's width there)."""
    rng = float(np.linalg.norm(np.asarray(xyz, dtype=np.float64)[:3] - np.asarray(frame.cam_pos, dtype=np.float64)))
    return rng / float(min(frame.fx, frame.fy))


def frame_valid_mask(frame: RgbdFrame) -> np.ndarray:
    """Pixels with a usable depth return; `frame_points_world` yields one point per True pixel, in order."""
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    return (depth > 0.05) & (depth < 5.0) & np.isfinite(depth)


def frame_points_world(frame: RgbdFrame) -> np.ndarray:
    """Unproject every valid depth pixel into an (N, 3) world point cloud."""
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    h, w = depth.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    valid = frame_valid_mask(frame)
    d = depth[valid]
    pts_cam = np.stack(
        [(uu[valid] - frame.cx) / frame.fx * d, (frame.cy - vv[valid]) / frame.fy * d, frame.z_sign * d], axis=1
    )
    cam_mat = np.asarray(frame.cam_rot, dtype=np.float64).reshape(3, 3)
    return pts_cam @ cam_mat.T + np.asarray(frame.cam_pos, dtype=np.float64)


def leading_face_offset(
    frame: RgbdFrame,
    anchor_xyz: np.ndarray,
    march_dir: np.ndarray,
    *,
    lead_in_m: float,
    reach_m: float,
    tube_radius_m: float = 0.015,
) -> float | None:
    """Signed offset (along `march_dir`, relative to `anchor_xyz`) of the first observed surface met when
    marching from `anchor - march_dir * lead_in_m`; None when the tube is empty (face not observed)."""
    pts = frame_points_world(frame)
    origin = np.asarray(anchor_xyz, dtype=np.float64) - march_dir * lead_in_m
    rel = pts - origin
    t = rel @ march_dir
    perp = np.linalg.norm(rel - np.outer(t, march_dir), axis=1)
    hit = (t >= 0.0) & (t <= lead_in_m + reach_m) & (perp <= tube_radius_m)
    if int(hit.sum()) < 3:
        return None
    return float(np.percentile(t[hit], 5.0)) - lead_in_m


def measure_receptacle_floor_z(
    frame: RgbdFrame,
    center_xyz: list[float],
    half_extents: list[float],
    yaw_rad: float,
    table_z: float,
    *,
    wall_frac: float = 0.25,
    floor_percentile: float = 50.0,
) -> float | None:
    """Measure the inner support surface of an open receptacle from depth (walls excluded by `wall_frac`)."""
    pts = frame_points_world(frame)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rel = pts[:, :2] - np.asarray(center_xyz[:2], dtype=np.float64)
    loc_x = rel[:, 0] * c + rel[:, 1] * s
    loc_y = -rel[:, 0] * s + rel[:, 1] * c
    # Inscribed ellipse: inside both round (bowl/plate) and rectangular (drawer/box) footprints.
    ax_x = max(1e-4, float(half_extents[0]) * (1.0 - wall_frac))
    ax_y = max(1e-4, float(half_extents[1]) * (1.0 - wall_frac))
    inner = (loc_x / ax_x) ** 2 + (loc_y / ax_y) ** 2 <= 1.0
    top_z = float(center_xyz[2]) + float(half_extents[2])
    zs = pts[inner, 2]
    zs = zs[(zs >= table_z - 0.01) & (zs <= top_z)]
    if zs.size < 20:
        return None
    return float(np.percentile(zs, floor_percentile))


def handle_bar_point(
    frame: RgbdFrame,
    box_uv: tuple[int, int, int, int],
    pull_dir: np.ndarray,
    *,
    table_z: float | None = None,
    proud_min_m: float = 0.008,
    min_points: int = 12,
) -> np.ndarray | None:
    """Fit the exposed bar inside the selected box, excluding table and adjacent handles."""
    u0, v0, u1, v1 = box_uv
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    h, w = depth.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    keep = (uu >= u0) & (uu < u1) & (vv >= v0) & (vv < v1) & (depth > 0.05) & (depth < 5.0) & np.isfinite(depth)
    d = depth[keep]
    cam = np.stack(
        [(uu[keep] - frame.cx) / frame.fx * d, (frame.cy - vv[keep]) / frame.fy * d, frame.z_sign * d], axis=1
    )
    pts = cam @ np.asarray(frame.cam_rot, dtype=np.float64).reshape(3, 3).T + np.asarray(frame.cam_pos, dtype=np.float64)
    if pts.shape[0] < min_points:
        return None
    u = np.asarray(pull_dir, dtype=np.float64)
    along = pts @ (u / np.linalg.norm(u))
    if table_z is not None:
        # A tightly cropped lower handle can have tabletop behind it.
        # Exclude that surface before estimating the front of the bar.
        above = pts[:, 2] > table_z + proud_min_m
        pts, along = pts[above], along[above]
        if len(pts) < min_points:
            return None
    # A neighbouring handle can overlap the crop. Estimate height from
    # the dominant band before fitting the long axis of the selected bar.
    if abs(u[2]) < .1:
        band = np.abs(pts[:,2] - np.median(pts[:,2])) <= 2 * proud_min_m
        pts, along = pts[band], along[band]
        if len(pts) < min_points:
            return None
    front = float(np.percentile(along, 95))
    proud = pts[along >= front - 2 * proud_min_m]
    if len(proud) < min_points:
        return None
    if front - float(np.median(along)) <= proud_min_m:
        # Allow tight crops only for a resolved narrow transverse bar.
        across = np.cross(u, [0., 0., 1.])
        span = np.ptp(proud @ across)
        if span < 2 * proud_min_m or np.ptp(proud[:, 2]) > span * .55:
            return None
    lo, hi = np.percentile(proud, [5, 95], axis=0)
    center = (lo + hi) * .5
    if table_z is not None and center[2]-table_z < .08:
        # The view of a low horizontal bar favours its upper surface.
        center[2] -= min((hi[2]-lo[2])*.3, .004)
    return center


CAP_TOP_BAND_M = 0.014  # two cluster voxels (7 mm each): the rim band of a cap seen from above
BODY_SPAN_FRAC = 0.75  # below the shoulder: the body's own radius, clear of the neck and cap
CAP_TOP_PERCENTILE = 99.5  # the cap's top disc is a small share of its points; a high percentile reads it


def capsule_mask(points: np.ndarray, caps: np.ndarray, pad_m: float) -> np.ndarray:
    """Which points lie inside any robot capsule `[ax, ay, az, bx, by, bz, radius]` (plus `pad_m`)."""
    keep = np.ones(len(points), dtype=bool)
    for cap in np.asarray(caps, dtype=np.float64).reshape(-1, 7):
        a, b, r = cap[:3], cap[3:6], float(cap[6]) + pad_m
        ab = b - a
        t = np.clip((points - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        keep &= np.linalg.norm(points - (a + t[:, None] * ab), axis=1) > r
    return ~keep


def drop_capsule_points(points: np.ndarray, caps: np.ndarray, pad_m: float) -> np.ndarray:
    """Points not inside any robot capsule (see `capsule_mask`)."""
    return points[~capsule_mask(points, caps, pad_m)]


def cap_profile(points: np.ndarray, center_xy: np.ndarray, search_radius_m: float, table_z: float) -> dict[str, Any]:
    """Cap of a bottle standing on the table, from world points near `center_xy` (no ground truth).

    The top is the highest surface; the cap's centre and radius come from the points in its top band (a
    disc seen from above); the body radius from the object below its shoulder, so a hand holding the body
    at mid height (its points dropped) still leaves body points to read.
    """
    xy = points[:, :2] - np.asarray(center_xy, dtype=np.float64)
    near = (np.hypot(xy[:, 0], xy[:, 1]) <= search_radius_m) & (points[:, 2] > table_z + 0.005)
    pts = points[near]
    empty: dict[str, Any] = {"top_z": None, "center": None, "radius_m": None, "body_radius_m": None}
    if len(pts) < 40:
        return empty
    top = float(np.percentile(pts[:, 2], CAP_TOP_PERCENTILE))
    band = pts[pts[:, 2] >= top - CAP_TOP_BAND_M]
    if len(band) < 10:
        return empty
    centre = band[:, :2].mean(axis=0)
    cap_r = float(np.percentile(np.hypot(*(band[:, :2] - centre).T), 95.0))
    lower = pts[pts[:, 2] <= table_z + BODY_SPAN_FRAC * (top - table_z)]
    body_r = None
    if len(lower) >= 10:
        body_r = float(np.percentile(np.hypot(*(lower[:, :2] - centre).T), 95.0))
    return {
        "top_z": top,
        "center": [float(centre[0]), float(centre[1])],
        "radius_m": cap_r,
        "body_radius_m": body_r,
    }
