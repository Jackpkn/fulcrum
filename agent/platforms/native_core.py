"""Zero-duplication `ctypes` bindings to Fulcrum's Rust/C11 engine (`libfulcrum_memory`).

Routes all hot-path `SO(3)` rotation math, quintic-Bezier trajectory profiling, 2-pass visual-sig
tag reconciliation, OpenGL depth unprojection, spheroid classification, and blocker parking
synthesis straight to compiled Rust (`crates/fulcrum-memory`).
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any

import numpy as np

from agent.platforms.base import RgbdFrame, _default_memory_lib_path


class _TagStateC(ctypes.Structure):
    _fields_ = [
        ("centroid", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("visual_sig", ctypes.c_float * 8),
        ("is_container", ctypes.c_uint32),
        ("region_anchor", ctypes.c_uint32),
    ]


class _ReconcileClusterC(ctypes.Structure):
    _fields_ = [
        ("centroid", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("mean_rgb", ctypes.c_float * 3),
        ("rgb_std", ctypes.c_float),
        ("has_rgb", ctypes.c_uint32),
    ]


_LIB: ctypes.CDLL | None = None


def _get_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and lib_path is None:
        return _LIB
    lib = ctypes.CDLL(str(Path(lib_path) if lib_path else _default_memory_lib_path()))
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.fulcrum_compute_visual_sig.argtypes = [c_f32_p, ctypes.c_uint32, c_f32_p, ctypes.c_uint32, ctypes.c_float, c_f32_p]
    lib.fulcrum_compute_visual_sig.restype = None

    lib.fulcrum_reconcile_tags.argtypes = [
        ctypes.POINTER(_TagStateC),
        ctypes.c_size_t,
        ctypes.POINTER(_ReconcileClusterC),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fulcrum_reconcile_tags.restype = None

    lib.fulcrum_build_ee_rot.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, c_f64_p]
    lib.fulcrum_build_ee_rot.restype = None

    lib.fulcrum_so3_rot_error.argtypes = [c_f64_p, c_f64_p, c_f64_p]
    lib.fulcrum_so3_rot_error.restype = None

    lib.fulcrum_slerp_rot.argtypes = [c_f64_p, c_f64_p, ctypes.c_double, c_f64_p]
    lib.fulcrum_slerp_rot.restype = None

    lib.fulcrum_estimate_payload_mass_kg.argtypes = [c_f64_p, ctypes.c_uint32]
    lib.fulcrum_estimate_payload_mass_kg.restype = ctypes.c_double

    lib.fulcrum_payload_duration_scale.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.fulcrum_payload_duration_scale.restype = ctypes.c_double

    lib.fulcrum_build_blended_arc.argtypes = [
        c_f64_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int32, c_f64_p, ctypes.c_size_t
    ]
    lib.fulcrum_build_blended_arc.restype = ctypes.c_size_t

    lib.fulcrum_quintic_slerp_trajectory.argtypes = [
        c_f64_p, ctypes.c_size_t, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, ctypes.c_size_t,
    ]
    lib.fulcrum_quintic_slerp_trajectory.restype = ctypes.c_size_t

    lib.fulcrum_linearize_depth_f32.argtypes = [c_f32_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_float, c_f32_p]
    lib.fulcrum_linearize_depth_f32.restype = None

    lib.fulcrum_unproject_pixel_3d.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, ctypes.c_int32, c_f64_p, c_f64_p,
    ]
    lib.fulcrum_unproject_pixel_3d.restype = ctypes.c_int32

    lib.fulcrum_find_clear_parking.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, ctypes.c_size_t, c_f64_p, ctypes.c_size_t,
        ctypes.c_double, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.fulcrum_find_clear_parking.restype = ctypes.c_int32

    lib.fulcrum_is_rolling_spheroid.argtypes = [c_f64_p]
    lib.fulcrum_is_rolling_spheroid.restype = ctypes.c_uint32

    if lib_path is None:
        _LIB = lib
    return lib


def compute_visual_sig(
    centroid: list[float],
    half_extents: list[float],
    mean_rgb: list[float] | None = None,
    rgb_std: float | None = None,
) -> np.ndarray:
    """Compute Rust 8-float topple-invariant shape + RGB + contrast signature via C-ABI."""
    _ = centroid
    he = np.ascontiguousarray(half_extents[:3], dtype=np.float32)
    out = np.empty(8, dtype=np.float32)
    has_rgb = 1 if (mean_rgb is not None and len(mean_rgb) >= 3) else 0
    rgb_arr = np.ascontiguousarray(mean_rgb[:3], dtype=np.float32) if has_rgb else None
    has_std = 1 if rgb_std is not None else 0
    std_val = float(rgb_std) if rgb_std is not None else 0.0
    _get_lib().fulcrum_compute_visual_sig(
        he.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        has_rgb,
        rgb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rgb_arr is not None else None,
        has_std,
        std_val,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


_TRACKED_AFFORDANCE_KEYS: tuple[str, ...] = (
    "mean_rgb", "rgb_std", "is_hollow_open", "is_thin_plate",
    "plate_lip", "curved_spine", "handle_grasp", "deformable_ridge",
)


def build_tag_entry(
    cluster: dict[str, Any],
    *,
    is_container: bool,
    region_anchor: bool = False,
) -> dict[str, Any]:
    """Construct a persistent tracked-object dictionary backed by Rust `compute_visual_sig`."""
    rgb = cluster.get("mean_rgb")
    rgb_std = cluster.get("rgb_std")
    sig = compute_visual_sig(cluster["centroid"], cluster["half_extents"], rgb, rgb_std)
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


def reconcile_tracked_tags(
    tags: dict[str, dict[str, Any]],
    clusters: list[dict[str, Any]],
    *,
    held_label: str | None,
    jaw_width_m: float,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Run Rust Pass-1/Pass-2 tag reconciliation over C-ABI and update tracked dictionaries."""
    labels = list(tags.keys())
    matched_labels: set[str] = set()
    if labels and clusters:
        t_arr = (_TagStateC * len(labels))()
        for i, lbl in enumerate(labels):
            meta = tags[lbl]
            sig = meta.get("visual_sig")
            if sig is None:
                sig = compute_visual_sig(
                    meta["pos_world"], meta["half_extents"], meta.get("mean_rgb"), meta.get("rgb_std")
                ).tolist()
            t_arr[i] = _TagStateC(
                centroid=(ctypes.c_float * 3)(*[float(v) for v in meta["pos_world"][:3]]),
                half_extents=(ctypes.c_float * 3)(*[float(v) for v in meta["half_extents"][:3]]),
                visual_sig=(ctypes.c_float * 8)(*[float(v) for v in sig[:8]]),
                is_container=1 if meta.get("is_container") else 0,
                region_anchor=1 if meta.get("region_anchor") else 0,
            )
        c_arr = (_ReconcileClusterC * len(clusters))()
        for j, cl in enumerate(clusters):
            rgb = cl.get("mean_rgb")
            has_rgb = 1 if (rgb is not None and len(rgb) >= 3) else 0
            c_arr[j] = _ReconcileClusterC(
                centroid=(ctypes.c_float * 3)(*[float(v) for v in cl["centroid"][:3]]),
                half_extents=(ctypes.c_float * 3)(*[float(v) for v in cl["half_extents"][:3]]),
                mean_rgb=(ctypes.c_float * 3)(*[float(v) for v in rgb[:3]]) if has_rgb else (ctypes.c_float * 3)(0.0, 0.0, 0.0),
                rgb_std=float(cl["rgb_std"]) if cl.get("rgb_std") is not None else 0.0,
                has_rgb=has_rgb,
            )
        matched_idx = (ctypes.c_int32 * len(labels))()
        _get_lib().fulcrum_reconcile_tags(t_arr, len(labels), c_arr, len(clusters), matched_idx)
        for i, lbl in enumerate(labels):
            ci = int(matched_idx[i])
            if 0 <= ci < len(clusters):
                cl = clusters[ci]
                meta = tags[lbl]
                meta["pos_world"] = list(cl["centroid"])
                meta["half_extents"] = list(cl["half_extents"])
                meta["quat_world"] = list(cl["quat_world"])
                for opt_k in _TRACKED_AFFORDANCE_KEYS:
                    if cl.get(opt_k) is not None:
                        meta[opt_k] = cl[opt_k]
                matched_labels.add(lbl)

    objects_out: list[dict[str, Any]] = []
    for lbl, meta in tags.items():
        entry = {"label": lbl, **meta}
        if lbl == held_label and jaw_width_m > 0.002:
            entry["visibility"] = "HeldByGripper"
            matched_labels.add(lbl)
        elif lbl not in matched_labels:
            entry["visibility"] = "Occluded"
        else:
            entry["visibility"] = "Visible"
        meta["visibility"] = entry["visibility"]
        objects_out.append(entry)
    return objects_out, matched_labels


def build_ee_rot(yaw_rad: float, tilt_deg: float = 0.0, tilt_dir_rad: float = 0.0) -> np.ndarray:
    out = np.empty((3, 3), dtype=np.float64)
    _get_lib().fulcrum_build_ee_rot(
        float(yaw_rad), float(tilt_deg), float(tilt_dir_rad),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def so3_rot_error(r_des: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    d = np.ascontiguousarray(r_des, dtype=np.float64).reshape(9)
    c = np.ascontiguousarray(r_cur, dtype=np.float64).reshape(9)
    out = np.empty(3, dtype=np.float64)
    _get_lib().fulcrum_so3_rot_error(
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def slerp_rot(r_start: np.ndarray, r_end: np.ndarray, alpha: float) -> np.ndarray:
    r0 = np.ascontiguousarray(r_start, dtype=np.float64).reshape(9)
    r1 = np.ascontiguousarray(r_end, dtype=np.float64).reshape(9)
    out = np.empty((3, 3), dtype=np.float64)
    _get_lib().fulcrum_slerp_rot(
        r0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(alpha),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def estimate_payload_mass_kg(half_extents: list[float] | None, *, is_thin_plate: bool = False) -> float:
    if not half_extents or len(half_extents) < 3:
        return 0.28 if is_thin_plate else 0.0
    he = np.ascontiguousarray(half_extents[:3], dtype=np.float64)
    return float(_get_lib().fulcrum_estimate_payload_mass_kg(he.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1 if is_thin_plate else 0))


def payload_duration_scale(payload_mass_kg: float, m_ref_kg: float = 0.22) -> float:
    return float(_get_lib().fulcrum_payload_duration_scale(float(payload_mass_kg), float(m_ref_kg)))


def build_blended_arc_points(
    waypoints: list[np.ndarray],
    *,
    blend_radius_m: float = 0.045,
    samples_per_corner: int = 5,
) -> list[np.ndarray]:
    if not waypoints:
        return []
    inp = np.ascontiguousarray(waypoints, dtype=np.float64).reshape(-1, 3)
    max_out = max(len(waypoints) * (max(3, int(samples_per_corner)) + 2), len(waypoints) + 2)
    out = np.empty((max_out, 3), dtype=np.float64)
    n = int(
        _get_lib().fulcrum_build_blended_arc(
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            inp.shape[0],
            float(blend_radius_m),
            int(samples_per_corner),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            max_out,
        )
    )
    return [out[i].copy() for i in range(n)]


class QuinticSlerpProfiler:
    """Native Rust precomputed minimum-jerk quintic + `SO(3)` SLERP trajectory profiler."""

    def __init__(
        self,
        polyline: list[np.ndarray],
        rot_start: np.ndarray,
        rot_end: np.ndarray,
        *,
        nominal_speed_m_s: float = 0.42,
        control_freq_hz: float = 20.0,
        payload_mass_kg: float = 0.0,
    ) -> None:
        pts = np.ascontiguousarray(polyline, dtype=np.float64).reshape(-1, 3)
        r0 = np.ascontiguousarray(rot_start, dtype=np.float64).reshape(9)
        r1 = np.ascontiguousarray(rot_end, dtype=np.float64).reshape(9)
        max_steps = 512
        pos = np.empty((max_steps, 3), dtype=np.float64)
        vel = np.empty((max_steps, 3), dtype=np.float64)
        rot = np.empty((max_steps, 3, 3), dtype=np.float64)
        n_steps = int(
            _get_lib().fulcrum_quintic_slerp_trajectory(
                pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pts.shape[0],
                r0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                r1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                float(nominal_speed_m_s),
                float(control_freq_hz),
                float(payload_mass_kg),
                pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                rot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                max_steps,
            )
        )
        self.horizon_steps = n_steps
        self._pos = pos[:n_steps]
        self._vel = vel[:n_steps]
        self._rot = rot[:n_steps]

    def sample(self, step_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = min(max(0, int(step_idx)), max(0, self.horizon_steps - 1))
        return self._pos[idx], self._vel[idx], self._rot[idx]


def linearize_opengl_depth(depth_buf: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    arr = np.ascontiguousarray(depth_buf, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.ascontiguousarray(arr[..., 0], dtype=np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    _get_lib().fulcrum_linearize_depth_f32(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arr.size,
        float(znear),
        float(zfar),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def unproject_pixel_3d(
    frame: RgbdFrame,
    u: float,
    v: float,
    *,
    patch_radius: int = 2,
) -> dict[str, Any] | None:
    d_arr = np.ascontiguousarray(frame.depth_m, dtype=np.float32)
    h, w = d_arr.shape[:2]
    crot = np.ascontiguousarray(frame.cam_rot, dtype=np.float64).reshape(9)
    cpos = np.ascontiguousarray(frame.cam_pos, dtype=np.float64).reshape(3)
    out_d = ctypes.c_double(0.0)
    out_xyz = np.empty(3, dtype=np.float64)
    ok = int(
        _get_lib().fulcrum_unproject_pixel_3d(
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w, h, float(u), float(v),
            float(frame.fx), float(frame.fy), float(frame.cx), float(frame.cy), float(frame.z_sign),
            crot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(patch_radius),
            ctypes.byref(out_d),
            out_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if not ok:
        return None
    return {
        "pixel_uv": [int(round(u)), int(round(v))],
        "depth_m": round(float(out_d.value), 4),
        "world_xyz": [round(float(c), 4) for c in out_xyz],
    }


def find_clear_parking_xyz(
    blocker_pos: list[float],
    blocker_he: list[float],
    avoid_points_xy: list[tuple[float, float]],
    clusters: list[dict[str, Any]],
    table_z: float,
    workspace_min: tuple[float, float, float],
    workspace_max: tuple[float, float, float],
) -> list[float] | None:
    bx, by = float(blocker_pos[0]), float(blocker_pos[1])
    b_rad = max(float(blocker_he[0]), float(blocker_he[1]), 0.035) + 0.035
    avoid = np.ascontiguousarray(avoid_points_xy, dtype=np.float64).reshape(-1, 2) if avoid_points_xy else np.empty((0, 2), dtype=np.float64)
    cl_rows = [
        [float(cl["centroid"][0]), float(cl["centroid"][1]), max(float(cl["half_extents"][0]), float(cl["half_extents"][1]))]
        for cl in clusters
    ]
    cl_arr = np.ascontiguousarray(cl_rows, dtype=np.float64).reshape(-1, 3) if cl_rows else np.empty((0, 3), dtype=np.float64)
    ws_min = np.ascontiguousarray(workspace_min[:3], dtype=np.float64)
    ws_max = np.ascontiguousarray(workspace_max[:3], dtype=np.float64)
    out = np.empty(3, dtype=np.float64)
    ok = int(
        _get_lib().fulcrum_find_clear_parking(
            bx, by, b_rad, float(blocker_he[2]),
            avoid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if avoid.shape[0] else None,
            avoid.shape[0],
            cl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if cl_arr.shape[0] else None,
            cl_arr.shape[0],
            float(table_z),
            ws_min.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ws_max.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    return out.tolist() if ok else None


def wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def is_rolling_spheroid(half_extents: list[float]) -> bool:
    he = np.ascontiguousarray(half_extents[:3], dtype=np.float64)
    return bool(_get_lib().fulcrum_is_rolling_spheroid(he.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
