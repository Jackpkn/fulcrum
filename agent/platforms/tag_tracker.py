"""Labelled-object tracking: tag entries plus the Rust cluster re-lock (`fulcrum-memory` tracker.rs)."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from typing import Any

import numpy as np

from agent.platforms.base import NATIVE_LIB, native_lib_path

# Measurement choices shared by the stack/occlusion resolvers below (each tolerance itself is derived from
# the frame's pixel footprint and the tracked extents):
TRIM = 0.02  # percentile trim each side: drops isolated outlier returns from a measured span
MIN_TRIMMED_POINTS = int(np.ceil(1 / TRIM))  # so the trimmed percentile lands on a real point
NEAR_HALF = 0.5  # a camera always sees at least the near half of a convex object along its depth axis
COLOUR_SIGMAS = 2.0  # two colour spreads apart = distinguishable (about 95% of a normal spread)

TRACKED_AFFORDANCE_KEYS: tuple[str, ...] = (
    "mean_rgb",
    "rgb_std",
    "chroma_std",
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
        "chroma_std": cluster.get("chroma_std"),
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
    # Consume the command hint once. A pending local search is private tracker
    # state, never a measured pose or evidence of goal completion.
    for meta in tags.values():
        if "_release_hint" in meta:
            meta["_pending_release"] = meta.pop("_release_hint")
    released = {lbl: m["_pending_release"] for lbl, m in tags.items() if "_pending_release" in m}
    tag_arr = (_TagC * max(1, len(labels)))()
    for i, lbl in enumerate(labels):
        meta = tags[lbl]
        flags = (
            (_TAG_REGION_ANCHOR if meta.get("region_anchor") else 0)
            | (_TAG_CONTAINER if meta.get("is_container") else 0)
            | (_TAG_HELD if lbl == held_label else 0)
            | (_TAG_RELEASE_PENDING if lbl in released and not meta.get("is_container") else 0)
        )
        tag_arr[i] = _TagC(_f3(released.get(lbl, meta["pos_world"])), _f3(meta["half_extents"]), _f4(meta.get("quat_world")),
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
        meta.pop("_occupied_bounds", None)
        if state == _SUPPORT:
            cluster = clusters[int(out_idx[i])]
            meta["_occupied_bounds"] = {
                "pos_world": list(cluster["centroid"]),
                "half_extents": list(cluster["half_extents"]),
                "quat_world": list(cluster.get("quat_world", [1., 0., 0., 0.])),
            }
            # Preserve the support plane and its dimensions, never the load height.
            matched_labels.add(label)
        if state == _MATCHED:
            matched_labels.add(label)
            meta.pop("_pending_release", None)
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
        objects_out.append({"label": label, **{k: v for k, v in meta.items() if not k.startswith("_")}})
    merged = [o for o in objects_out if o["visibility"] == "Merged"]
    if frame is None:
        return objects_out, matched_labels
    from agent.platforms.rgbd_geometry import frame_points_world, pixel_footprint_m

    def reveal(obj: dict[str, Any], pos: list[float]) -> None:
        obj.update(pos_world=pos, visibility="Visible")
        tags[obj["label"]].update(pos_world=pos, visibility="Visible")
        tags[obj["label"]].pop("_pending_release", None)
        matched_labels.add(obj["label"])

    # Two nested plates read as one support. Only the upper plate can be used again, and only if exactly one
    # cluster is the union of the two plate footprints.
    plates = [o for o in merged if o.get("is_thin_plate")]
    if len(plates) == 2:
        base, top = sorted(plates, key=lambda o: released.get(o["label"], o["pos_world"])[2])
        prior = released.get(top["label"], top["pos_world"])
        stack = match_plate_stack(clusters, base, top, prior, pixel_footprint_m(frame, base["pos_world"]))
        if stack is not None:
            reveal(top, stack)
            # A contrasting object may be included in the same support box.
            for item in merged:
                if not item.get("is_thin_plate"):
                    others = [o for o in objects_out if o["label"] not in (item["label"], top["label"])]
                    point = measure_contrasting_item(frame, top, item, others)
                    if point is not None:
                        reveal(item, point)
    if len(merged) == 2:
        plate, item = sorted(merged, key=lambda o: o["half_extents"][2])
        if plate.get("is_thin_plate") and item.get("is_hollow_open") and not item.get("is_thin_plate"):
            sample_m = pixel_footprint_m(frame, plate["pos_world"])
            poses = measure_stacked_rims(frame_points_world(frame), plate, item, sample_m)
            if poses is not None:
                for obj, pos in zip((plate, item), poses):
                    reveal(obj, pos)
    return objects_out, matched_labels


def match_plate_stack(
    clusters: list[dict[str, Any]], base: dict, top: dict, prior: list[float], sample_m: float
) -> list[float] | None:
    """Upper plate pose if exactly one cluster is the nested pair.

    A nested plate self-centres on the base's foot ring, so the pair reads as one plate-sized footprint over
    both plates: its centre lies inside both plates' boxes; its footprint is no smaller than the near half of a
    plate and no larger than a plate whose tag saw only its near half (a tag can under-measure by that much);
    it is taller than one plate (the second plate's evidence; items resting on the stack may add any height).
    Every bound allows one sample of box error."""
    he = np.asarray(top["half_extents"], dtype=float)
    b, t = np.asarray(base["pos_world"], dtype=float), np.asarray(prior, dtype=float)
    if t[2] <= b[2] + sample_m:
        return None
    matches = [
        c for c in clusters
        if all((np.abs(np.asarray(c["centroid"][:2]) - p[:2]) <= he[:2] + sample_m).all() for p in (b, t))
        and (NEAR_HALF * he[:2] - sample_m <= np.asarray(c["half_extents"][:2])).all()
        and (np.asarray(c["half_extents"][:2]) <= he[:2] / NEAR_HALF + sample_m).all()
        and 2 * he[2] + sample_m < 2 * c["half_extents"][2]
    ]
    if len(matches) != 1:
        return None
    c = matches[0]
    return [float(c["centroid"][0]), float(c["centroid"][1]), float(c["centroid"][2] + c["half_extents"][2] - he[2])]


def _chroma(rgb: Any) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=float)
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), np.finfo(float).eps)


def measure_contrasting_item(
    frame: Any, support: dict, item: dict, others: list[dict] | tuple[dict, ...] = ()
) -> list | None:
    """Locate an item on a stack by its brightness-independent colour and its measured span.

    Item and support are distinct when their mean chromas lie more than COLOUR_SIGMAS of their own chroma
    spreads apart (measured by perception when each was a separate cluster); item pixels are those within
    COLOUR_SIGMAS of the item's spread and nearer the item's colour than the support's or any `others`'."""
    from agent.platforms.rgbd_geometry import frame_points_world, frame_valid_mask, pixel_footprint_m

    if any(o.get("mean_rgb") is None or not o.get("chroma_std") for o in (item, support)):
        return None
    ref, base = _chroma(item["mean_rgb"]), _chroma(support["mean_rgb"])
    sig_item, sig_sup = float(item["chroma_std"]), float(support["chroma_std"])
    if np.linalg.norm(ref - base) <= COLOUR_SIGMAS * (sig_item + sig_sup):
        return None
    points = frame_points_world(frame)
    rgb = frame.rgb[frame_valid_mask(frame)]
    delta = points - support["pos_world"]
    size = np.asarray(item["half_extents"], dtype=float)
    radius = max(support["half_extents"][:2]) + max(size[:2])
    near = (np.linalg.norm(delta[:, :2], axis=1) < radius) & (delta[:, 2] > 0)
    chroma = _chroma(rgb[near])
    d_item = np.linalg.norm(chroma - ref, axis=1)
    rivals = [base] + [_chroma(o["mean_rgb"]) for o in others if o.get("mean_rgb") is not None]
    nearest_rival = np.min([np.linalg.norm(chroma - r, axis=1) for r in rivals], axis=0)
    sample = points[near][(d_item < COLOUR_SIGMAS * sig_item) & (d_item < nearest_rival)]
    if len(sample) < MIN_TRIMMED_POINTS:
        return None
    lo, hi = np.percentile(sample, [100 * TRIM, 100 * (1 - TRIM)], axis=0)
    diag = np.linalg.norm(size[:2])
    span = np.linalg.norm((hi - lo)[:2]) / (2 * diag)
    slack = 2 * pixel_footprint_m(frame, support["pos_world"]) / diag  # one sample of box error each side
    if not NEAR_HALF - slack <= span <= 1 + slack:
        return None
    return ((lo + hi) / 2).tolist()


def measure_stacked_rims(
    points: np.ndarray, plate: dict, item: dict, sample_m: float
) -> tuple[list, list] | None:
    """Resolve a merged round vessel resting on a plate from two depth bands (the plate lip, the vessel above).

    `sample_m` is the depth-sample spacing at the plate (`pixel_footprint_m`); every tolerance is in samples."""
    center = np.asarray(plate["pos_world"], dtype=float)
    base = np.asarray(plate["half_extents"], dtype=float)
    top = np.asarray(item["half_extents"], dtype=float)
    # The band gap is the plate's half-height plus a sample: a partial view can halve a measured height, so no
    # plate point rises that far above its box top. The plate must be round (box sides agree to a sample each
    # side) and the vessel must rise above the gap by at least one sample.
    gap = base[2] + sample_m
    if max(base[:2]) - min(base[:2]) > 2 * sample_m or 2 * top[2] < gap + sample_m:
        return None
    # A vessel resting on the plate has its centre over the plate, so its points lie within the two radii.
    r_plate = max(base[:2]) + sample_m
    radial = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    keep = radial < r_plate + max(top[:2])
    local, radial = points[keep], radial[keep]
    lip = center[2] + base[2]
    # Plate band: its dish between the lip and its centre plane. Vessel band: above the gap.
    lower = local[(radial < r_plate) & (local[:, 2] > lip - base[2]) & (local[:, 2] < lip + sample_m)]
    upper = local[local[:, 2] > lip + gap]
    if min(len(lower), len(upper)) < MIN_TRIMMED_POINTS:
        return None
    poses = []
    for band, size in ((lower, base), (upper, top)):
        lo, hi = np.percentile(band, [100 * TRIM, 100 * (1 - TRIM)], axis=0)
        span = (hi[:2] - lo[:2]) / (2 * size[:2])
        slack = 2 * sample_m / size[:2]  # one sample of box error on each side
        # No axis may exceed the box (more means a neighbour leaked into the band); the depth axis shows at
        # least its near half; the axis across the view is seen whole (trimmed span >= 1 - 2*TRIM).
        if (span > 1 + slack).any() or (span < NEAR_HALF - slack).any() or not (span >= 1 - 2 * TRIM - slack).any():
            return None
        pos = (lo + hi) / 2
        pos[2] = hi[2] - size[2]
        poses.append(pos.tolist())
    # Resting, not floating: the vessel's measured top is no higher above the lip than its height plus a sample.
    if poses[1][2] + top[2] - lip > 2 * top[2] + sample_m:
        return None
    return poses[0], poses[1]


# --- Rust binding (`fulcrum-memory` tracker.rs) ---------------------------------------------------

_TAG_REGION_ANCHOR, _TAG_CONTAINER, _TAG_HELD, _TAG_RELEASE_PENDING = 1, 2, 4, 8
_MATCHED, _MERGED, _SUPPORT = 1, 2, 3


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
