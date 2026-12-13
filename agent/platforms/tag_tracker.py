"""Labelled-object tracking: tag entries plus the Rust cluster re-lock (`fulcrum-memory` tracker.rs)."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from typing import Any

import numpy as np

from agent.platforms.base import NATIVE_LIB, native_lib_path

TRACKED_AFFORDANCE_KEYS: tuple[str, ...] = (
    "mean_rgb",
    "rgb_std",
    "is_hollow_open",
    "is_thin_plate",
    "plate_lip",
    "curved_spine",
    "handle_grasp",
    "deformable_ridge",
)


def build_tag_entry(
    cluster: dict[str, Any],
    *,
    is_container: bool,
    region_anchor: bool = False,
) -> dict[str, Any]:
    """Construct a persistent tracked-object dictionary from an observed 3D RGB-D cluster."""
    rgb = cluster.get("mean_rgb")
    rgb_std = cluster.get("rgb_std")
    sig = visual_signature(cluster["centroid"], cluster["half_extents"], rgb, rgb_std)
    entry: dict[str, Any] = {
        "pos_world": list(cluster["centroid"]),
        "half_extents": list(cluster["half_extents"]),
        "quat_world": list(cluster["quat_world"]),
        "mean_rgb": list(rgb) if rgb is not None else None,
        "rgb_std": rgb_std,
        "visual_sig": sig.tolist(),
        "is_container": bool(is_container),
        "is_hollow_open": bool(cluster.get("is_hollow_open", False)),
    }
    if region_anchor:
        entry["region_anchor"] = True
    for opt_k in ("handle_grasp", "deformable_ridge", "curved_spine", "plate_lip"):
        if cluster.get(opt_k) is not None:
            entry[opt_k] = cluster[opt_k]
    if cluster.get("is_thin_plate"):
        entry["is_thin_plate"] = True
    return entry


def _apply_cluster_update(meta: dict[str, Any], cluster: dict[str, Any]) -> None:
    meta["pos_world"] = list(cluster["centroid"])
    meta["half_extents"] = list(cluster["half_extents"])
    meta["quat_world"] = list(cluster["quat_world"])
    for opt_k in TRACKED_AFFORDANCE_KEYS:
        if cluster.get(opt_k) is not None:
            meta[opt_k] = cluster[opt_k]


def _ref_signature(meta: dict[str, Any]) -> np.ndarray:
    sig = meta.get("visual_sig")
    if sig:
        return np.asarray(sig, dtype=np.float32)
    return visual_signature(meta["pos_world"], meta["half_extents"], meta.get("mean_rgb"), meta.get("rgb_std"))


def reconcile_tracked_tags(
    tags: dict[str, dict[str, Any]],
    clusters: list[dict[str, Any]],
    *,
    held_label: str | None,
    jaw_width_m: float,
    frame: Any = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Re-lock `tags` against fresh 3D `clusters` with the Rust tracker (`fulcrum_relock_tags`)."""
    labels = list(tags)
    released = {lbl: m["_release_hint"] for lbl, m in tags.items() if "_release_hint" in m}
    tag_arr = (_TagC * max(1, len(labels)))()
    for i, lbl in enumerate(labels):
        meta = tags[lbl]
        flags = (
            (_TAG_REGION_ANCHOR if meta.get("region_anchor") else 0)
            | (_TAG_CONTAINER if meta.get("is_container") else 0)
            | (_TAG_HELD if lbl == held_label else 0)
        )
        tag_arr[i] = _TagC(_f3(meta.pop("_release_hint", meta["pos_world"])), _f3(meta["half_extents"]), _f4(meta.get("quat_world")),
                           (ctypes.c_float * 8)(*_ref_signature(meta)), flags)  # fmt: skip
    cl_arr = (_ClusterC * max(1, len(clusters)))()
    for i, c in enumerate(clusters):
        cl_arr[i] = _cluster_c(c)
    out_idx = (ctypes.c_int32 * max(1, len(labels)))()
    out_state = (ctypes.c_uint8 * max(1, len(labels)))()
    if _lib().fulcrum_relock_tags(tag_arr, len(labels), cl_arr, len(clusters), out_idx, out_state) != 0:
        raise RuntimeError("fulcrum_relock_tags rejected its input")

    matched_labels: set[str] = set()
    objects_out: list[dict[str, Any]] = []
    for i, label in enumerate(labels):
        meta = tags[label]
        state = int(out_state[i])
        if state == _MATCHED:
            matched_labels.add(label)
            _apply_cluster_update(meta, clusters[int(out_idx[i])])
        if label == held_label and jaw_width_m > 0.002:
            visibility = "HeldByGripper"
            matched_labels.add(label)
        elif state == _MERGED:
            visibility = "Merged"
        elif label not in matched_labels:
            visibility = "Occluded"
        else:
            visibility = "Visible"
        meta["visibility"] = visibility
        objects_out.append({"label": label, **meta})
    merged = [o for o in objects_out if o["visibility"] == "Merged"]
    # A nested stack has one observable support surface. Only the upper
    # plate can be used again, and only if a unique raised footprint fits.
    plates = [o for o in merged if o.get("is_thin_plate")]
    if len(plates) == 2:
        base, top = sorted(plates, key=lambda o: released.get(o["label"], o["pos_world"])[2])
        prior = released.get(top["label"], top["pos_world"])
        he = top["half_extents"]
        matches = [
            c for c in clusters
            if all(abs(c["centroid"][i] - prior[i]) < he[i] * 0.4
                   and abs(c["centroid"][i] - base["pos_world"][i]) < he[i] * 0.4
                   and 0.85 < c["half_extents"][i] / he[i] < 1.2 for i in range(2))
            and 1.2 < c["half_extents"][2] / he[2] < 2.4
        ]
        if len(matches) == 1 and prior[2] > base["pos_world"][2] + 0.004:
            stack = matches[0]
            pos = list(stack["centroid"])
            pos[2] += stack["half_extents"][2] - he[2]
            top.update(pos_world=pos, visibility="Visible")
            tags[top["label"]].update(pos_world=pos, visibility="Visible")
            matched_labels.add(top["label"])
            # A contrasting object may be included in the same support box.
            if frame is not None:
                for item in merged:
                    if not item.get("is_thin_plate"):
                        point = measure_contrasting_item(frame, top, item)
                        if point is not None:
                            item.update(pos_world=point, visibility="Visible")
                            tags[item["label"]].update(pos_world=point, visibility="Visible")
                            matched_labels.add(item["label"])
    if frame is not None and len(merged) == 2:
        plate, item = sorted(merged, key=lambda o: o["half_extents"][2])
        if plate.get("is_thin_plate") and item.get("is_hollow_open") and not item.get("is_thin_plate"):
            from agent.platforms.rgbd_geometry import frame_points_world

            poses = measure_stacked_rims(frame_points_world(frame), plate, item)
            if poses is not None:
                for obj, pos in zip((plate, item), poses):
                    obj.update(pos_world=pos, visibility="Visible")
                    tags[obj["label"]].update(pos_world=pos, visibility="Visible")
                    matched_labels.add(obj["label"])
    return objects_out, matched_labels


def measure_contrasting_item(frame: Any, support: dict, item: dict) -> list | None:
    """Use brightness-independent RGB and measured span to locate an item on a stack."""
    from agent.platforms.rgbd_geometry import frame_points_world

    if item.get("mean_rgb") is None or support.get("mean_rgb") is None:
        return None
    colors = np.array([item["mean_rgb"], support["mean_rgb"]], dtype=float)
    ref, base = colors / np.maximum(colors.sum(axis=1, keepdims=True), 1e-6)
    if np.linalg.norm(ref - base) < 0.16:
        return None
    depth = frame.depth_m
    rgb = frame.rgb[(depth > 0.05) & (depth < 5.0)].astype(float)
    points = frame_points_world(frame)
    delta = points - support["pos_world"]
    size = item["half_extents"]
    radius = max(support["half_extents"][:2]) + max(size[:2])
    near = (np.linalg.norm(delta[:, :2], axis=1) < radius) & (delta[:, 2] > 0)
    rgb = rgb[near]
    chroma = rgb / np.maximum(rgb.sum(axis=1, keepdims=True), 1e-6)
    sample = points[near][np.linalg.norm(chroma - ref, axis=1) < 0.10]
    if len(sample) < 40:
        return None
    lo, hi = np.percentile(sample, [2, 98], axis=0)
    span = np.linalg.norm((hi - lo)[:2]) / (2 * np.linalg.norm(size[:2]))
    if not 0.6 < span < 1.4:
        return None
    return ((lo + hi) / 2).tolist()


def measure_stacked_rims(points: np.ndarray, plate: dict, item: dict) -> tuple[list, list] | None:
    """Resolve a merged round vessel and plate only with two visible depth bands."""
    center = np.asarray(plate["pos_world"])
    base = np.asarray(plate["half_extents"])
    top = np.asarray(item["half_extents"])
    if min(base[:2]) < 0.8 * max(base[:2]) or top[2] < 0.015:
        return None
    # Include near misses in the measurement, without clipping to the desired footprint.
    local = points[np.linalg.norm(points[:, :2] - center[:2], axis=1) < max(base[:2]) + max(top[:2]) + 0.02]
    lip = center[2] + base[2]
    lower = local[(np.linalg.norm(local[:, :2] - center[:2], axis=1) < max(base[:2]) + 0.02)
                  & (local[:, 2] > lip - 0.009) & (local[:, 2] < lip + 0.003)]
    upper = local[local[:, 2] > lip + 0.012]
    if min(len(lower), len(upper)) < 40:
        return None
    poses = []
    for band, size in ((lower, base), (upper, top)):
        lo, hi = np.percentile(band, [2, 98], axis=0)
        span = (hi[:2] - lo[:2]) / (2 * size[:2])
        # The near side of the plate is often the only visible part along one axis.
        if min(span) < 0.55 or max(span) < 0.75 or max(span) > 1.25:
            return None
        pos = (lo + hi) / 2
        pos[2] = hi[2] - size[2]
        poses.append(pos.tolist())
    if not 0.5 < (poses[1][2] + top[2] - lip) / (2 * top[2]) < 1.25:
        return None
    return poses[0], poses[1]


# --- Rust binding (`fulcrum-memory` tracker.rs) ---------------------------------------------------

_TAG_REGION_ANCHOR, _TAG_CONTAINER, _TAG_HELD = 1, 2, 4
_MATCHED, _MERGED = 1, 2


class _TagC(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("quat", ctypes.c_float * 4),
        ("signature", ctypes.c_float * 8),
        ("flags", ctypes.c_uint32),
    ]


class _ClusterC(ctypes.Structure):
    _fields_ = [
        ("centroid", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("quat", ctypes.c_float * 4),
        ("mean_rgb", ctypes.c_float * 3),
        ("rgb_std", ctypes.c_float),
        ("has_rgb", ctypes.c_uint32),
    ]


def _f3(v: Any) -> ctypes.Array:
    return (ctypes.c_float * 3)(*[float(x) for x in list(v)[:3]])


def _f4(q: Any) -> ctypes.Array:
    return (ctypes.c_float * 4)(*[float(x) for x in (list(q) if q is not None else [1.0, 0.0, 0.0, 0.0])[:4]])


def _cluster_c(c: dict[str, Any]) -> _ClusterC:
    rgb = c.get("mean_rgb")
    std = c.get("rgb_std")
    return _ClusterC(
        _f3(c["centroid"]), _f3(c["half_extents"]), _f4(c.get("quat_world")),
        _f3(rgb if rgb is not None and len(rgb) >= 3 else [0.0, 0.0, 0.0]),
        float("nan") if std is None else float(std), 1 if rgb is not None and len(rgb) >= 3 else 0,
    )  # fmt: skip


@lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(native_lib_path(NATIVE_LIB)))
    lib.fulcrum_relock_tags.argtypes = [ctypes.POINTER(_TagC), ctypes.c_uint32, ctypes.POINTER(_ClusterC),
                                        ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8)]  # fmt: skip
    lib.fulcrum_relock_tags.restype = ctypes.c_int32
    fp = ctypes.POINTER(ctypes.c_float)
    lib.fulcrum_visual_signature.argtypes = [fp, fp, fp, ctypes.c_float, fp]
    lib.fulcrum_visual_signature.restype = ctypes.c_int32
    return lib


def visual_signature(
    centroid: list[float],
    half_extents: list[float],
    mean_rgb: list[float] | None = None,
    rgb_std: float | None = None,
) -> np.ndarray:
    """Topple-invariant 8-float shape (+ colour) signature, computed in Rust."""
    out = (ctypes.c_float * 8)()
    rgb = _f3(mean_rgb) if mean_rgb is not None and len(mean_rgb) >= 3 else None
    std = float("nan") if rgb_std is None else float(rgb_std)
    if _lib().fulcrum_visual_signature(_f3(centroid), _f3(half_extents), rgb, std, out) != 0:
        raise RuntimeError("fulcrum_visual_signature rejected its input")
    return np.asarray(out[:], dtype=np.float32)
