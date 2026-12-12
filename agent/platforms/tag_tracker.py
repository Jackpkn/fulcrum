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
) -> tuple[list[dict[str, Any]], set[str]]:
    """Re-lock `tags` against fresh 3D `clusters` with the Rust tracker (`fulcrum_relock_tags`)."""
    labels = list(tags)
    tag_arr = (_TagC * max(1, len(labels)))()
    for i, lbl in enumerate(labels):
        meta = tags[lbl]
        flags = (
            (_TAG_REGION_ANCHOR if meta.get("region_anchor") else 0)
            | (_TAG_CONTAINER if meta.get("is_container") else 0)
            | (_TAG_HELD if lbl == held_label else 0)
        )
        tag_arr[i] = _TagC(_f3(meta["pos_world"]), _f3(meta["half_extents"]), _f4(meta.get("quat_world")),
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
    return objects_out, matched_labels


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
