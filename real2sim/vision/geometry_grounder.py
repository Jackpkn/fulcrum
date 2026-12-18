"""Projective 2D-mask-to-3D geometry grounding, pixel color sampling, and camera fitting."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

import cv2
import numpy as np

from real2sim.models import (
    CameraSpec,
    GeomShape,
    ObjectSpec,
    SupportSpec,
    obj_mesh_bounds,
    shape_bottom_offset,
)

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
    (236, 112, 99),
)


@dataclass(frozen=True)
class FittedTableView:
    camera: CameraSpec | None
    homography_img_to_xy: np.ndarray | None
    cam_pos: np.ndarray | None
    cam_forward: np.ndarray | None
    cam_up: np.ndarray | None
    fx: float
    fy: float


def _canonicalize_table_quad(
    quad_norm: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Orders 4 image corners consistently as [front_left, front_right, back_right, back_left]."""
    pts = [(float(x), float(y)) for x, y in quad_norm]
    # Larger image Y is lower on screen -> closer front edge; smaller image Y is higher -> back edge.
    by_y = sorted(pts, key=lambda p: p[1])
    top2 = sorted(by_y[:2], key=lambda p: p[0])
    bot2 = sorted(by_y[2:], key=lambda p: p[0])
    back_left, back_right = top2[0], top2[1]
    front_left, front_right = bot2[0], bot2[1]
    return [front_left, front_right, back_right, back_left]


def fit_table_camera_and_homography(
    image_shape_hw: tuple[int, int],
    support: SupportSpec,
    table_quad_norm: Sequence[tuple[float, float]] | None,
    *,
    hfov_deg: float = 64.0,
) -> FittedTableView:
    """Fits planar tabletop homography & OpenCV PnP camera (invariant to vertical image cropping)."""
    h, w = image_shape_hw
    fx = 0.5 * float(w) / math.tan(math.radians(0.5 * hfov_deg))
    fy = fx
    fovy_deg = math.degrees(2.0 * math.atan(0.5 * float(h) / max(1e-6, fy)))
    if not table_quad_norm or len(table_quad_norm) != 4:
        return FittedTableView(None, None, None, None, None, fx, fy)

    ordered = _canonicalize_table_quad(table_quad_norm)
    img_pts = np.array([[x * w, y * h] for x, y in ordered], dtype=np.float64)
    cx, cy, cz = support.center_xyz
    hx, hy, hz = support.half_extents
    z_top = cz + hz
    world_3d = np.array(
        [
            [cx - hx, cy + hy, z_top],  # front_left
            [cx - hx, cy - hy, z_top],  # front_right
            [cx + hx, cy - hy, z_top],  # back_right
            [cx + hx, cy + hy, z_top],  # back_left
        ],
        dtype=np.float64,
    )

    H, _ = cv2.findHomography(img_pts.astype(np.float32), world_3d[:, :2].astype(np.float32))
    K = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(world_3d, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return FittedTableView(None, H, None, None, None, fx, fy)

    R_cv, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R_cv.T @ tvec).reshape(3)
    right = R_cv[0, :]
    down = R_cv[1, :]
    up = -down
    forward = R_cv[2, :]

    dist = float(np.linalg.norm(np.array([cx, cy, z_top]) - cam_pos))
    points_at_table = float(np.dot(np.array([cx, cy, z_top]) - cam_pos, forward)) > 0.0
    upright = float(up[2]) > 0.05 and float(cam_pos[2]) > z_top + 0.03 and 0.20 < dist < 6.0
    if not (points_at_table and upright):
        return _front_fallback_camera_view(support, ordered, w, h, fx, fy, fovy_deg, H)

    cam_spec = CameraSpec(
        name="r2s_preview",
        pos_xyz=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
        xyaxes=(
            float(right[0]),
            float(right[1]),
            float(right[2]),
            float(up[0]),
            float(up[1]),
            float(up[2]),
        ),
        fovy_deg=float(fovy_deg),
    )
    return FittedTableView(cam_spec, H, cam_pos, forward, up, fx, fy)


def _front_fallback_camera_view(
    support: SupportSpec,
    ordered_quad: Sequence[tuple[float, float]],
    w: int,
    h: int,
    fx: float,
    fy: float,
    fovy_deg: float,
    homography: np.ndarray | None,
) -> FittedTableView:
    """Computes a front-elevated camera matching cropped horizontal table spans cleanly."""
    cx, cy, cz = support.center_xyz
    hx, hy, hz = support.half_extents
    z_top = cz + hz
    # Estimate viewing distance so full support width `2*hy` and edge baskets fit cleanly inside horizontal FOV.
    cam_dist = max(0.75, (hy * 1.25) * (fx / max(1.0, 0.5 * float(w))))
    cam_pos = np.array([cx - cam_dist, cy, z_top + 0.34], dtype=np.float64)
    target = np.array([cx, cy, z_top + 0.05], dtype=np.float64)
    forward = target - cam_pos
    forward = forward / max(1e-9, float(np.linalg.norm(forward)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / max(1e-9, float(np.linalg.norm(right)))
    up = np.cross(right, forward)
    cam_spec = CameraSpec(
        name="r2s_preview",
        pos_xyz=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
        xyaxes=(
            float(right[0]),
            float(right[1]),
            float(right[2]),
            float(up[0]),
            float(up[1]),
            float(up[2]),
        ),
        fovy_deg=float(max(32.0, min(52.0, fovy_deg * 1.5))),
    )
    return FittedTableView(cam_spec, homography, cam_pos, forward, up, fx, fy)


def sample_table_rgba(
    rgb: np.ndarray,
    table_quad_norm: Sequence[tuple[float, float]] | None,
    object_masks: Sequence[np.ndarray],
    fallback_rgba: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Samples median wood/tabletop color from pixels inside `table_quad_norm` outside object masks."""
    if not table_quad_norm or len(table_quad_norm) != 4:
        return fallback_rgba
    h, w = rgb.shape[:2]
    pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in _canonicalize_table_quad(table_quad_norm)], dtype=np.int32)
    table_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(table_mask, [pts], 1)
    fg = table_mask.astype(bool)
    kernel = np.ones((5, 5), dtype=np.uint8)
    for m in object_masks:
        dil = cv2.dilate(m.astype(np.uint8), kernel, iterations=1).astype(bool)
        fg &= ~dil
    if int(np.count_nonzero(fg)) < 50:
        return fallback_rgba
    med = np.median(rgb[fg], axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2]), 1.0)


def sample_mask_rgb(rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float, float] | None:
    """Samples true pigment RGB inside an eroded segmentation mask (rejecting white glare)."""
    area = int(np.count_nonzero(mask))
    if area < 12:
        return None
    work = mask
    if area > 120:
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
        if int(np.count_nonzero(eroded)) >= 24:
            work = eroded

    pts = rgb[work]
    max_ch = pts.max(axis=1)
    min_ch = pts.min(axis=1)
    non_glare = pts[~((max_ch > 244) & ((max_ch - min_ch) < 20))]
    chosen = non_glare if len(non_glare) >= 20 else pts
    med = np.median(chosen, axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2]))


def ground_objects_with_masks(
    rgb: np.ndarray,
    objects: list[ObjectSpec],
    masks: Sequence[np.ndarray | None],
    support: SupportSpec,
    view: FittedTableView,
    boxes_norm: Sequence[tuple[float, float, float, float] | None] | None = None,
) -> list[ObjectSpec]:
    """Updates world (X, Y), physical silhouette proportions, colors, and containment from pixel masks."""
    h, w = rgb.shape[:2]
    cx, cy, cz = support.center_xyz
    hx, hy, hz = support.half_extents
    z_top = cz + hz

    # Infer container nesting from 2D mask containment if inside_of was omitted.
    mask_areas = [int(np.count_nonzero(m)) if m is not None else 0 for m in masks]
    updated = list(objects)
    for i, obj in enumerate(updated):
        m_i = masks[i]
        if obj.inside_of is not None or m_i is None or mask_areas[i] < 20:
            continue
        if obj.shape.kind in ("hollow_box", "hollow_cylinder") or not obj.movable:
            continue
        ys_i = np.where(m_i)[0]
        v_bot_i = float(np.percentile(ys_i, 96))
        for j, cand in enumerate(updated):
            if i == j or cand.shape.kind not in ("hollow_box", "hollow_cylinder"):
                continue
            m_j = masks[j]
            if m_j is None or mask_areas[j] <= mask_areas[i]:
                continue
            overlap = float(np.count_nonzero(m_i & m_j)) / float(mask_areas[i])
            ys_j = np.where(m_j)[0]
            v_bot_j = float(np.percentile(ys_j, 96))
            if overlap >= 0.42 and v_bot_i <= v_bot_j + 0.04 * h:
                updated[i] = replace(updated[i], inside_of=cand.id)
                break

    for i, obj in enumerate(updated):
        m = masks[i]
        if m is None or int(np.count_nonzero(m)) < 16:
            continue

        # 1. Sample pixel color for solid opaque / ceramic items; skip sparse wireframe baskets (gaps show table!).
        sampled_rgb = sample_mask_rgb(rgb, m)
        rgba = obj.rgba
        mat_kind = obj.material.kind if obj.material is not None else "opaque"
        is_wire_basket = obj.shape.kind == "hollow_box" and (
            "wire" in obj.category.lower() or "basket" in obj.category.lower()
        )
        if sampled_rgb is not None and not is_wire_basket:
            if mat_kind == "glass":
                # Clear glass vessels show background wood/wall through walls; keep crisp crystal tint.
                rgba = (obj.rgba[0], obj.rgba[1], obj.rgba[2], min(obj.rgba[3], 0.30))
            elif mat_kind == "clear_plastic":
                bottle_tint = _sample_bottle_accent_rgb(rgb, m) if obj.shape.kind == "bottle" else sampled_rgb
                tint = bottle_tint if bottle_tint is not None else sampled_rgb
                # Keep clear plastic transparent while retaining hue so bottle label/cap matches photo.
                rgba = (
                    0.35 * obj.rgba[0] + 0.65 * tint[0],
                    0.35 * obj.rgba[1] + 0.65 * tint[1],
                    0.35 * obj.rgba[2] + 0.65 * tint[2],
                    min(obj.rgba[3], 0.34),
                )
            else:
                rgba = (sampled_rgb[0], sampled_rgb[1], sampled_rgb[2], obj.rgba[3])

        ys, xs = np.where(m)
        v_top = float(np.percentile(ys, 3))
        v_bot = float(np.percentile(ys, 97))
        u_left = float(np.percentile(xs, 3))
        u_right = float(np.percentile(xs, 97))
        if boxes_norm is not None and i < len(boxes_norm) and boxes_norm[i] is not None:
            bx1, by1, bx2, by2 = boxes_norm[i]  # type: ignore[misc]
            # Anchor full outer bounds cleanly when SAM drops shaded faces, handles, or clear glass walls.
            span_w = max(1.0, (bx2 - bx1) * w)
            span_h = max(1.0, (by2 - by1) * h)
            if mat_kind in ("glass", "clear_plastic"):
                u_left = min(u_left, bx1 * w + 0.01 * span_w)
                u_right = max(u_right, bx2 * w - 0.01 * span_w)
                v_top = min(v_top, by1 * h + 0.01 * span_h)
                v_bot = max(v_bot, by2 * h - 0.01 * span_h)
            elif (u_right - u_left) < 0.80 * span_w or (v_bot - v_top) < 0.80 * span_h:
                u_left = min(u_left, bx1 * w + 0.04 * span_w)
                u_right = max(u_right, bx2 * w - 0.04 * span_w)
                v_top = min(v_top, by1 * h + 0.02 * span_h)
                v_bot = max(v_bot, by2 * h - 0.02 * span_h)
        bot_band = xs[ys >= np.percentile(ys, 90)]
        u_foot = float(np.median(bot_band)) if len(bot_band) > 0 else 0.5 * (u_left + u_right)

        pos_xyz = obj.pos_xyz
        shape = obj.shape
        if view.homography_img_to_xy is not None:
            pt = np.array([[[u_foot, v_bot]]], dtype=np.float32)
            xy = cv2.perspectiveTransform(pt, view.homography_img_to_xy)[0, 0]
            wx = float(np.clip(xy[0], cx - hx * 1.05, cx + hx * 1.05))
            wy = float(np.clip(xy[1], cy - hy * 1.05, cy + hy * 1.05))
            pos_xyz = (wx, wy, obj.pos_xyz[2])

            if view.cam_pos is not None and view.cam_forward is not None and view.cam_up is not None:
                p_world = np.array([wx, wy, z_top], dtype=np.float64)
                depth = max(0.20, float(np.dot(p_world - view.cam_pos, view.cam_forward)))
                cos_pitch = max(0.35, float(view.cam_up[2]))
                sin_pitch = math.sqrt(max(0.0, 1.0 - cos_pitch * cos_pitch))
                world_w = ((u_right - u_left) * depth) / view.fx
                raw_h = ((v_bot - v_top) * depth) / (view.fy * cos_pitch)
                # Remove top-face depth foreshortening (~0.75 * world_w * sin_pitch) from elevated view.
                world_h = max(0.55 * raw_h, raw_h - 0.75 * world_w * sin_pitch)
                shape = _rescale_analytic_shape(shape, world_w=world_w, world_h=world_h)

        # Keep ground Z synchronized cleanly with new shape height (including scaled .obj meshes).
        if obj.inside_of is None:
            pos_xyz = (pos_xyz[0], pos_xyz[1], z_top + shape_bottom_offset(shape) + 0.0008)

        updated[i] = replace(obj, pos_xyz=pos_xyz, shape=shape, rgba=rgba)

    return updated


def _sample_bottle_accent_rgb(rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float, float] | None:
    """Finds dominant chromatic label/cap color on transparent bottle masks for matching sleeve/cap tint."""
    pts = rgb[mask].astype(np.float32)
    if len(pts) < 20:
        return None
    sat = pts.max(axis=1) - pts.min(axis=1)
    chroma = pts[sat > 38.0]
    if len(chroma) < 12:
        return None
    med = np.median(chroma, axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2]))


def _rescale_analytic_shape(shape: GeomShape, *, world_w: float, world_h: float) -> GeomShape:
    """Adjusts primitive/bottle/hollow/mesh dimensions smoothly from silhouette projection within physical bounds."""
    w_clamped = float(np.clip(world_w, 0.028, 0.48))
    h_clamped = float(np.clip(world_h, 0.024, 0.42))
    if shape.kind == "mesh" and shape.asset_path:
        bounds = obj_mesh_bounds(shape.asset_path)
        if bounds is None:
            return shape
        dx = max(1e-4, bounds[1][0] - bounds[0][0])
        dy = max(1e-4, bounds[1][1] - bounds[0][1])
        dz = max(1e-4, bounds[1][2] - bounds[0][2])
        s_xy = float(np.clip(w_clamped / max(dx, dy), 0.35, 2.5))
        s_z = float(np.clip(h_clamped / dz, 0.35, 2.5))
        return replace(shape, scale=(s_xy, s_xy, s_z))
    if shape.kind == "cylinder":
        return replace(shape, radius=float(np.clip(0.5 * w_clamped, 0.016, 0.16)), half_height=0.5 * h_clamped)
    if shape.kind == "hollow_cylinder":
        r = float(np.clip(0.5 * w_clamped, 0.025, 0.18))
        hh = 0.5 * h_clamped
        t = min(shape.wall_thickness or 0.006, 0.40 * min(r, hh))
        return replace(shape, radius=r, half_height=hh, wall_thickness=t)
    if shape.kind == "bottle":
        br = float(np.clip(0.5 * w_clamped, 0.020, 0.075))
        body_hh = max(0.028, 0.34 * h_clamped)
        neck_hh = max(0.012, 0.16 * h_clamped)
        neck_r = float(np.clip(0.42 * br, 0.009, br * 0.65))
        return replace(shape, body_radius=br, body_half_height=body_hh, neck_radius=neck_r, neck_half_height=neck_hh)
    if shape.kind in ("box", "hollow_box") and shape.half_extents is not None:
        old_hx, old_hy, _ = shape.half_extents
        hy_new = float(np.clip(0.5 * w_clamped, 0.025, 0.24))
        aspect = old_hx / max(1e-4, old_hy)
        hx_new = float(np.clip(hy_new * aspect, 0.025, 0.24))
        hz_new = 0.5 * h_clamped
        if shape.kind == "hollow_box":
            t = min(shape.wall_thickness or 0.008, 0.40 * min(hx_new, hy_new, hz_new))
            return replace(shape, half_extents=(hx_new, hy_new, hz_new), wall_thickness=t)
        return replace(shape, half_extents=(hx_new, hy_new, hz_new))
    return shape


def render_segmentation_overlay(
    rgb: np.ndarray,
    objects: Sequence[ObjectSpec],
    masks: Sequence[np.ndarray | None],
    table_quad_norm: Sequence[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Renders colored instance masks, tabletop boundary quad, and object labels for visual audit."""
    canvas = rgb.astype(np.float32).copy()
    h, w = canvas.shape[:2]

    for idx, (obj, mask) in enumerate(zip(objects, masks)):
        if mask is None or not np.any(mask):
            continue
        col = np.array(_PALETTE[idx % len(_PALETTE)], dtype=np.float32)
        canvas[mask] = 0.55 * canvas[mask] + 0.45 * col

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    if table_quad_norm and len(table_quad_norm) == 4:
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in table_quad_norm], dtype=np.int32)
        cv2.polylines(bgr, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

    for idx, (obj, mask) in enumerate(zip(objects, masks)):
        if mask is None or not np.any(mask):
            continue
        ys, xs = np.where(mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        col_rgb = _PALETTE[idx % len(_PALETTE)]
        col_bgr = (col_rgb[2], col_rgb[1], col_rgb[0])
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col_bgr, 2)
        cv2.putText(
            bgr,
            obj.id,
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            col_bgr,
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
