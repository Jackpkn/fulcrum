"""Two-pass 3D visual-signature object re-locking and clone-safe global re-identification."""

from __future__ import annotations

from typing import Any

import numpy as np

from agent.platforms.arm_collision import compute_visual_sig_py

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
    sig = compute_visual_sig_py(cluster["centroid"], cluster["half_extents"], rgb, rgb_std)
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
    return np.asarray(
        meta.get("visual_sig")
        or compute_visual_sig_py(
            meta["pos_world"],
            meta["half_extents"],
            meta.get("mean_rgb"),
            meta.get("rgb_std"),
        ),
        dtype=np.float32,
    )


SIZE_RATIO_RANGE = (0.55, 1.8)  # largest-extent ratio a re-lock may accept (sorted dims: topple-invariant)
ENCLOSE_MARGIN_M = 0.01


def _yaw_of(quat: list[float]) -> float:
    return 2.0 * float(np.arctan2(float(quat[3]), float(quat[0])))


def _encloses(cluster: dict[str, Any], pt: list[float]) -> bool:
    """True when world point `pt` lies inside the cluster's oriented box (plus a small margin)."""
    c = np.asarray(cluster["centroid"], dtype=np.float64)
    he = np.asarray(cluster["half_extents"], dtype=np.float64) + ENCLOSE_MARGIN_M
    yaw = _yaw_of(cluster.get("quat_world", [1.0, 0.0, 0.0, 0.0]))
    d = np.asarray(pt, dtype=np.float64) - c
    cy, sy = np.cos(yaw), np.sin(yaw)
    local = np.array([d[0] * cy + d[1] * sy, -d[0] * sy + d[1] * cy, d[2]])
    return bool(np.all(np.abs(local) <= he))


def _size_consistent(meta: dict[str, Any], cluster: dict[str, Any]) -> bool:
    ref = max(float(v) for v in meta["half_extents"])
    obs = max(float(v) for v in cluster["half_extents"])
    ratio = obs / max(ref, 1e-4)
    return SIZE_RATIO_RANGE[0] <= ratio <= SIZE_RATIO_RANGE[1]


def reconcile_tracked_tags(
    tags: dict[str, dict[str, Any]],
    clusters: list[dict[str, Any]],
    *,
    held_label: str | None,
    jaw_width_m: float,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Re-lock `tags` against fresh 3D `clusters` (Pass 1 local < 10 cm, Pass 2 global re-ID)."""
    cl_sigs = [
        compute_visual_sig_py(c["centroid"], c["half_extents"], c.get("mean_rgb"), c.get("rgb_std"))
        for c in clusters
    ]
    used_cl = [False] * len(clusters)
    matched_labels: set[str] = set()
    unmatched_labels: list[str] = []
    # A cluster enclosing 2+ tracked objects (e.g. a bowl resting inside a drawer) is a composite:
    # re-fitting any member to it would corrupt that member's geometry, so members keep their last pose.
    merged_labels: set[str] = set()
    for i, c in enumerate(clusters):
        inside = [lbl for lbl, meta in tags.items() if lbl != held_label and _encloses(c, meta["pos_world"])]
        if len(inside) >= 2:
            used_cl[i] = True
            merged_labels.update(inside)

    # Pass 1: Local spatial + visual-signature re-lock (< 10 cm; tighter for box_uv region anchors).
    for label, meta in tags.items():
        if label in merged_labels:
            continue
        ref_pos = np.asarray(meta["pos_world"], dtype=np.float64)
        ref_sig = _ref_signature(meta)
        is_region = bool(meta.get("region_anchor", False))
        ref_max_xy = max(0.01, float(meta["half_extents"][0]), float(meta["half_extents"][1]))
        best_i = -1
        best_score = 1e9
        for i, c in enumerate(clusters):
            if used_cl[i]:
                continue
            d = float(np.linalg.norm(np.asarray(c["centroid"]) - ref_pos))
            if d >= (0.06 if is_region else 0.10):
                continue
            if is_region:
                c_max_xy = max(0.01, float(c["half_extents"][0]), float(c["half_extents"][1]))
                if c_max_xy > 1.8 * ref_max_xy or c_max_xy < 0.45 * ref_max_xy:
                    continue
            if not _size_consistent(meta, c):
                continue
            sig_err = float(np.linalg.norm(ref_sig - cl_sigs[i]))
            if sig_err > 0.065:
                continue
            sc = d + 0.8 * sig_err
            if sc < best_score:
                best_score = sc
                best_i = i
        if best_i >= 0:
            used_cl[best_i] = True
            matched_labels.add(label)
            _apply_cluster_update(meta, clusters[best_i])
        else:
            unmatched_labels.append(label)

    # Pass 2: Workspace-wide topple-invariant RGB+shape re-ID for movable non-container items only.
    # Stationary containers and `box_uv` sub-region anchors must never teleport across workspace
    # when occluded by the robot arm.
    for label in unmatched_labels:
        meta = tags[label]
        if meta.get("region_anchor") or meta.get("is_container"):
            continue
        ref_sig = _ref_signature(meta)
        best_i, best_err, second_err = -1, 1e9, 1e9
        for i in range(len(clusters)):
            if used_cl[i]:
                continue
            err = float(np.linalg.norm(ref_sig - cl_sigs[i]))
            if err < best_err:
                second_err = best_err
                best_err = err
                best_i = i
            elif err < second_err:
                second_err = err
        if best_i >= 0 and best_err <= 0.036:
            if second_err < 1e8 and second_err < max(best_err * 1.35, best_err + 0.008):
                continue
            used_cl[best_i] = True
            matched_labels.add(label)
            _apply_cluster_update(meta, clusters[best_i])

    objects_out: list[dict[str, Any]] = []
    for label, meta in tags.items():
        entry = {"label": label, **meta}
        if label == held_label and jaw_width_m > 0.002:
            entry["visibility"] = "HeldByGripper"
            matched_labels.add(label)
        elif label in merged_labels:
            entry["visibility"] = "Merged"
        elif label not in matched_labels:
            entry["visibility"] = "Occluded"
        else:
            entry["visibility"] = "Visible"
        meta["visibility"] = entry["visibility"]
        objects_out.append(entry)

    return objects_out, matched_labels
