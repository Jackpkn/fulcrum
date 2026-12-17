"""Measure a released object during the normal withdrawal, before home occludes it."""

from __future__ import annotations

import numpy as np

from agent.platforms.rgbd_geometry import (
    frame_points_world,
    frame_valid_mask,
    pixel_footprint_m,
)
from agent.platforms.tag_tracker import measure_stacked_rims


def measure_lid(points, rgb, support, item):
    """Fit a contrasting round top inside a deep receptacle. Return no pose on ambiguous evidence."""
    base = np.array(support["pos_world"])
    size = np.array(support["half_extents"])
    half = np.array(item["half_extents"])
    if not item.get("mean_rgb") or not support.get("mean_rgb"):
        return None
    if min(half[:2]) < 0.8 * max(half[:2]) or half[2] < min(half[:2]):
        return None
    radius = min(size[:2])
    if size[2] < half[2] or radius < max(half[:2]) * 1.25:
        return None
    ref = np.array(item["mean_rgb"])
    background = np.array(support["mean_rgb"])
    contrast = np.linalg.norm(ref - background)
    if contrast < 0.18:
        return None
    # Both a high wall and an interior surface must be in the current image.
    distance = np.linalg.norm(points[:, :2] - base[:2], axis=1)
    edge = (
        (distance > radius * 0.75)
        & (distance < max(size[:2]) * 1.25)
        & (abs(points[:, 2] - base[2] - size[2]) < 0.012)
    )
    if edge.sum() < 30 or np.ptp(points[edge, :2], axis=0).min() < radius:
        return None
    expected = base[2] - size[2] + 2 * half[2]
    mask = (distance < radius * 0.72) & (abs(points[:, 2] - expected) < half[2] * 0.45)
    sample = points[mask]
    colors = rgb[mask] / 255.0
    sample = sample[np.linalg.norm(colors - ref, axis=1) < min(0.24, contrast * 0.45)]
    if len(sample) < 50:
        return None
    top = np.median(sample[:, 2])
    disk = sample[abs(sample[:, 2] - top) < 0.006]
    if len(disk) < len(sample) * 0.55:
        return None
    lo, hi = np.percentile(disk[:, :2], [3, 97], axis=0)
    xy = (lo + hi) / 2
    ratio = (hi - lo) / (2 * half[:2])
    if np.any(ratio < 0.68) or np.any(ratio > 1.2):
        return None
    if np.linalg.norm(xy - base[:2]) + max(half[:2]) >= radius:
        return None
    # Reject split patches and annular edges that have no top in the middle.
    norm = np.linalg.norm((disk[:, :2] - xy) / half[:2], axis=1)
    if (norm < 0.45).mean() < 0.12 or (norm > 1.15).mean() > 0.06:
        return None
    lo, hi = np.percentile(points[edge], [3, 97], axis=0)
    wall_center = (lo + hi) * 0.5
    wall_center[2] = np.median(points[edge, 2]) - size[2]
    if np.linalg.norm(wall_center[:2] - base[:2]) > 0.02:
        return None
    return wall_center.tolist(), [*xy.tolist(), float(top - half[2])]


def measure_nested_rims(points, base, item):
    """Check two distinct concentric rims with a hollow upper profile."""
    center = np.asarray(base["pos_world"])
    a, b = (np.asarray(x["half_extents"]) for x in (base, item))
    r, t = (np.mean(x[:2]) for x in (a, b))
    if not 0 < t < r or any(min(x[:2]) < 0.9 * max(x[:2]) for x in (a, b)):
        return None
    d = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    z = points[:, 2] - center[2]
    lower = points[(d > max(t, 0.8 * r)) & (d < 1.12 * r) & (z > 0) & (z < 1.5 * a[2])]
    upper = points[(d < 1.15 * r) & (z > 1.35 * b[2]) & (z < 2 * b[2] + 1.5 * a[2])]
    if min(len(lower), len(upper)) < 50:
        return None
    poses = []
    for band, rad, half in [(lower, r, a), (upper, t, b)]:
        lo, hi = np.percentile(band, [2, 98], axis=0)
        if np.any(abs((hi[:2] - lo[:2]) / (2 * rad) - 1) > 0.2):
            return None
        # Fit the circle to the visible arc. An occluded far edge biases
        # the midpoint of a bounding box toward the camera.
        local = band[:, :2] - center[:2]
        params, _, rank, _ = np.linalg.lstsq(
            np.c_[2 * local, np.ones(len(local))], np.sum(local**2, axis=1), rcond=None
        )
        if rank < 3:
            return None
        xy = center[:2] + params[:2]
        delta = band[:, :2] - xy
        circle = np.linalg.norm(delta, axis=1)
        if np.mean(abs(circle - rad) < 0.2 * rad) < 0.8:
            return None
        bins = np.histogram(
            np.arctan2(delta[:, 1], delta[:, 0]), bins=12, range=(-np.pi, np.pi)
        )[0]
        if (bins > 2).sum() < 8:
            return None
        poses.append([*xy.tolist(), float(hi[2] - half[2])])
    if np.linalg.norm(np.subtract(poses[0][:2], poses[1][:2])) > r - t:
        return None
    if abs(poses[1][2] - b[2] - poses[0][2]) > a[2]:
        return None
    return poses


def release_view(adapter, label, *, support_label=None):
    if adapter._held_label is not None:
        return None
    if support_label is None:
        if len(adapter._active_support_labels) != 1:
            return None
        support_label = next(iter(adapter._active_support_labels))
    dst = support_label
    item, base = adapter._tags.get(label), adapter._tags.get(dst)
    if (
        not item
        or not base
        or adapter._jaw_width_m() < 0.6 * adapter.profile.gripper_max_width_m
    ):
        return None
    plate = base.get("is_thin_plate") and item.get("is_hollow_open")
    if not plate and not base.get("is_container"):
        return None
    frame = adapter._capture_masked_wrist_rgbd()
    points = frame_points_world(frame)
    if plate:
        sample = pixel_footprint_m(frame, base["pos_world"])
        poses = measure_stacked_rims(points, base, item, sample) or measure_nested_rims(
            points, base, item
        )
        if poses is None:
            return None
        support_pos, pos = poses
    else:
        poses = measure_lid(points, frame.rgb[frame_valid_mask(frame)], base, item)
        if poses is None:
            return None
        support_pos, pos = poses
    return {
        k: dict(
            pos_world=p, half_extents=list(obj["half_extents"]), visibility="Visible"
        )
        for k, p, obj in [(label, pos, item), (dst, support_pos, base)]
    }


def exposed_load(frame, item, support, lib):
    """Verify a merged load locally. Never publish the fit as a new tag."""
    import ctypes

    if frame is None or item.get("mean_rgb") is None:
        return None
    prior = np.array(
        [*support["pos_world"], *support["half_extents"],
         *item["half_extents"], *item["mean_rgb"]], dtype=np.float64,
    )
    if prior.shape != (12,):
        return None
    points = frame_points_world(frame)
    colors = frame.rgb[frame_valid_mask(frame)]
    cloud = np.ascontiguousarray(np.column_stack((points, colors / 255.)), dtype=np.float64)
    if cloud.shape != (len(points), 6):
        return None
    out = np.empty(3, dtype=np.float64)
    fit = lib.fulcrum_surface_fit
    fit.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    fit.restype = ctypes.c_bool
    if fit(cloud.ctypes.data, len(points), prior.ctypes.data, out.ctypes.data):
        return out.tolist()
    return None
