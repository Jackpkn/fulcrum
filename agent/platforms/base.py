"""Core Platform Adapter contract (`T_k = Tool_k o (Phi, Psi) o Omega_kappa`) and native Rust/NEON
RGB-D perception binding (Rust native library `libfulcrum_mujoco`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ctypes
from dataclasses import dataclass, field
from pathlib import Path
import platform
from typing import Any

import numpy as np

MAX_RGBD_CLUSTERS = 64


@dataclass(frozen=True)
class RobotProfile:
    """Platform-specific physical profile `kappa` (zero hardcoded constants in skills)."""

    name: str
    dof: int
    table_z_m: float
    arm_base_xyz: tuple[float, float, float]
    gripper_max_width_m: float
    workspace_min_m: tuple[float, float, float]
    workspace_max_m: tuple[float, float, float]
    cameras: tuple[str, ...] = ("overhead_cam", "wrist_cam")
    depth_source: str = "metric_rgbd"


@dataclass
class RgbdFrame:
    """Calibrated RGB + metric depth frame with exact camera intrinsics and world pose."""

    camera: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_m: np.ndarray  # (H, W) float32 metric Z-depth in meters
    fx: float
    fy: float
    cx: float
    cy: float
    z_sign: float  # -1.0 for MuJoCo/OpenGL (-Z forward, +Y up), +1.0 for OpenCV (+Z forward, +Y down)
    cam_pos: tuple[float, float, float]
    cam_rot: tuple[float, ...]  # 9 floats row-major 3x3 world rotation R_c
    extra: dict[str, Any] = field(default_factory=dict)


class _DepthCameraSpecC(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("stride_px", ctypes.c_int32),
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
        ("z_sign", ctypes.c_float),
        ("cam_rot", ctypes.c_float * 9),
        ("cam_pos", ctypes.c_float * 3),
    ]


class _ClusterAffordanceC(ctypes.Structure):
    _fields_ = [
        ("is_hollow_open", ctypes.c_uint32),
        ("has_side_handle", ctypes.c_uint32),
        ("is_deformable_ridge", ctypes.c_uint32),
        ("has_curved_spine", ctypes.c_uint32),
        ("is_thin_plate", ctypes.c_uint32),
        ("fill_ratio", ctypes.c_float),
        ("handle_xyz", ctypes.c_float * 3),
        ("handle_yaw_rad", ctypes.c_float),
        ("ridge_xyz", ctypes.c_float * 3),
        ("ridge_yaw_rad", ctypes.c_float),
        ("spine_xyz", ctypes.c_float * 3),
        ("spine_yaw_rad", ctypes.c_float),
        ("spine_width_m", ctypes.c_float),
        ("plate_lip_xyz", ctypes.c_float * 3),
        ("plate_lip_yaw_rad", ctypes.c_float),
        ("plate_tilt_rad", ctypes.c_float),
    ]


class _RgbdClusterC(ctypes.Structure):
    _fields_ = [
        ("centroid", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("quat_world", ctypes.c_float * 4),
        ("mean_rgb", ctypes.c_float * 3),
        ("rgb_std", ctypes.c_float),
        ("point_count", ctypes.c_uint32),
        ("has_rgb", ctypes.c_uint32),
        ("affordance", _ClusterAffordanceC),
        ("chroma_std", ctypes.c_float),
    ]


def native_lib_path(crate: str) -> Path:
    """Path of a built Fulcrum Rust `cdylib` (e.g. `fulcrum_memory`, `fulcrum_control`)."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    ext = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / f"{prefix}{crate}.{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing {prefix}{crate}.{ext}. Build with `cargo build --release` in {repo_root}.")


# The single Rust library Python loads: `fulcrum-mujoco`'s cdylib also exports the perception
# (`fulcrum-memory`) and motion (`fulcrum-control`) C ABIs it links.
NATIVE_LIB = "fulcrum_mujoco"


def _default_memory_lib_path() -> Path:
    return native_lib_path(NATIVE_LIB)


class NativeRgbdPerception:
    """Zero-copy `ctypes` bridge to Fulcrum's C11/NEON + Rust RGB-D cluster extractor (`Phi`)."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        path = Path(lib_path) if lib_path else _default_memory_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._lib.fulcrum_rgbd_extract_clusters.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(_DepthCameraSpecC),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_RgbdClusterC),
            ctypes.c_uint32,
        ]
        self._lib.fulcrum_rgbd_extract_clusters.restype = ctypes.c_int32

        self._lib.fulcrum_rgbd_extract_multiview.argtypes = [
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(_DepthCameraSpecC),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_RgbdClusterC),
            ctypes.c_uint32,
        ]
        self._lib.fulcrum_rgbd_extract_multiview.restype = ctypes.c_int32

        self._lib.fulcrum_check_capsules_against_depth_cloud.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_DepthCameraSpecC),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.fulcrum_check_capsules_against_depth_cloud.restype = ctypes.c_float

    def extract_clusters(
        self,
        frame: RgbdFrame,
        profile: RobotProfile,
        *,
        mask_u8: np.ndarray | None = None,
        stride_px: int = 2,
        voxel_size_m: float = 0.012,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Extract oriented 3D clusters + auto-estimated `table_z` from a calibrated depth frame."""
        depth = np.ascontiguousarray(frame.depth_m, dtype=np.float32)
        h, w = depth.shape[:2]
        cam = _DepthCameraSpecC(
            width=w,
            height=h,
            stride_px=max(1, int(stride_px)),
            fx=float(frame.fx),
            fy=float(frame.fy),
            cx=float(frame.cx),
            cy=float(frame.cy),
            z_sign=float(frame.z_sign),
            cam_rot=(ctypes.c_float * 9)(*[float(v) for v in frame.cam_rot]),
            cam_pos=(ctypes.c_float * 3)(*[float(v) for v in frame.cam_pos]),
        )
        ws_min = (ctypes.c_float * 3)(*[float(v) for v in profile.workspace_min_m])
        ws_max = (ctypes.c_float * 3)(*[float(v) for v in profile.workspace_max_m])
        table_z = ctypes.c_float(profile.table_z_m)
        out_buf = (_RgbdClusterC * MAX_RGBD_CLUSTERS)()

        rgb_ptr: Any = None
        rgb_arr: np.ndarray | None = None
        if frame.rgb is not None and frame.rgb.shape[:2] == (h, w) and frame.rgb.ndim == 3 and frame.rgb.shape[2] >= 3:
            rgb_arr = np.ascontiguousarray(frame.rgb[:, :, :3], dtype=np.uint8)
            rgb_ptr = rgb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        mask_ptr: Any = None
        m_arr: np.ndarray | None = None
        if mask_u8 is not None:
            m_arr = np.ascontiguousarray(mask_u8, dtype=np.uint8)
            mask_ptr = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        n = self._lib.fulcrum_rgbd_extract_clusters(
            depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rgb_ptr,
            mask_ptr,
            ctypes.byref(cam),
            ws_min,
            ws_max,
            float(voxel_size_m),
            ctypes.byref(table_z),
            out_buf,
            MAX_RGBD_CLUSTERS,
        )
        return float(table_z.value), self._unpack_clusters(out_buf, n)

    @staticmethod
    def _unpack_clusters(out_buf: Any, n: int) -> list[dict[str, Any]]:
        clusters: list[dict[str, Any]] = []
        for i in range(max(0, n)):
            c = out_buf[i]
            aff = c.affordance
            entry: dict[str, Any] = {
                "cluster_id": i + 1,
                "point_count": int(c.point_count),
                "centroid": [round(float(v), 4) for v in c.centroid],
                "half_extents": [round(float(v), 4) for v in c.half_extents],
                "quat_world": [round(float(v), 5) for v in c.quat_world],
                "is_hollow_open": bool(aff.is_hollow_open),
                "fill_ratio": round(float(aff.fill_ratio), 3),
            }
            if c.has_rgb:
                entry["mean_rgb"] = [round(float(v), 4) for v in c.mean_rgb]
                entry["rgb_std"] = round(float(c.rgb_std), 4)
                entry["chroma_std"] = round(float(c.chroma_std), 4)
            if aff.has_side_handle:
                entry["handle_grasp"] = {
                    "xyz": [round(float(v), 4) for v in aff.handle_xyz],
                    "yaw_rad": round(float(aff.handle_yaw_rad), 4),
                }
            if aff.is_deformable_ridge:
                entry["deformable_ridge"] = {
                    "xyz": [round(float(v), 4) for v in aff.ridge_xyz],
                    "yaw_rad": round(float(aff.ridge_yaw_rad), 4),
                }
            if aff.has_curved_spine:
                entry["curved_spine"] = {
                    "xyz": [round(float(v), 4) for v in aff.spine_xyz],
                    "yaw_rad": round(float(aff.spine_yaw_rad), 4),
                    "width_m": round(float(aff.spine_width_m), 4),
                }
            if aff.is_thin_plate:
                entry["is_thin_plate"] = True
                entry["plate_lip"] = {
                    "xyz": [round(float(v), 4) for v in aff.plate_lip_xyz],
                    "yaw_rad": round(float(aff.plate_lip_yaw_rad), 4),
                    "tilt_rad": round(float(aff.plate_tilt_rad), 4),
                }
            clusters.append(entry)
        return clusters

    def extract_multiview_clusters(
        self,
        frames: list[RgbdFrame],
        profile: RobotProfile,
        *,
        cur_arm_caps: np.ndarray | None = None,
        stride_px: int = 2,
        voxel_size_m: float = 0.010,
        robot_pad_m: float = 0.020,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Fuse multiple calibrated RGB-D views (e.g. `agentview` + `wrist_cam`) while masking robot capsules."""
        if not frames:
            raise ValueError("extract_multiview_clusters requires at least one RgbdFrame")
        n_cams = len(frames)
        depth_keep: list[np.ndarray] = []
        rgb_keep: list[np.ndarray | None] = []
        cam_arr = (_DepthCameraSpecC * n_cams)()
        d_ptrs = (ctypes.POINTER(ctypes.c_float) * n_cams)()
        r_ptrs = (ctypes.POINTER(ctypes.c_uint8) * n_cams)()

        for idx, frame in enumerate(frames):
            d_arr = np.ascontiguousarray(frame.depth_m, dtype=np.float32)
            depth_keep.append(d_arr)
            h, w = d_arr.shape[:2]
            cam_arr[idx] = _DepthCameraSpecC(
                width=w,
                height=h,
                stride_px=max(1, int(frame.extra.get("stride_px", stride_px))),
                fx=float(frame.fx),
                fy=float(frame.fy),
                cx=float(frame.cx),
                cy=float(frame.cy),
                z_sign=float(frame.z_sign),
                cam_rot=(ctypes.c_float * 9)(*[float(v) for v in frame.cam_rot]),
                cam_pos=(ctypes.c_float * 3)(*[float(v) for v in frame.cam_pos]),
            )
            d_ptrs[idx] = d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if frame.rgb is not None and frame.rgb.shape[:2] == (h, w) and frame.rgb.ndim == 3 and frame.rgb.shape[2] >= 3:
                rc = np.ascontiguousarray(frame.rgb[:, :, :3], dtype=np.uint8)
                rgb_keep.append(rc)
                r_ptrs[idx] = rc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            else:
                rgb_keep.append(None)

        caps_ptr: Any = None
        n_caps = 0
        caps_c: np.ndarray | None = None
        if cur_arm_caps is not None and cur_arm_caps.size > 0:
            caps_c = np.ascontiguousarray(cur_arm_caps, dtype=np.float32).reshape(-1, 7)
            n_caps = int(caps_c.shape[0])
            caps_ptr = caps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        ws_min = (ctypes.c_float * 3)(*[float(v) for v in profile.workspace_min_m])
        ws_max = (ctypes.c_float * 3)(*[float(v) for v in profile.workspace_max_m])
        table_z = ctypes.c_float(profile.table_z_m)
        out_buf = (_RgbdClusterC * MAX_RGBD_CLUSTERS)()
        n = self._lib.fulcrum_rgbd_extract_multiview(
            d_ptrs,
            r_ptrs,
            cam_arr,
            n_caps and n_cams or n_cams,
            caps_ptr,
            n_caps,
            float(robot_pad_m),
            ws_min,
            ws_max,
            float(voxel_size_m),
            ctypes.byref(table_z),
            out_buf,
            MAX_RGBD_CLUSTERS,
        )
        return float(table_z.value), self._unpack_clusters(out_buf, n)

    def check_capsules_clearance(
        self,
        frame: RgbdFrame,
        profile: RobotProfile,
        *,
        table_z: float,
        cur_arm_caps: np.ndarray,
        query_caps: np.ndarray,
        exclude_aabbs: np.ndarray | None = None,
        stride_px: int = 2,
        robot_pad_m: float = 0.018,
    ) -> tuple[float, int]:
        """Run C11/NEON whole-arm swept-capsule clearance check against a live depth frame."""
        depth = np.ascontiguousarray(frame.depth_m, dtype=np.float32)
        h, w = depth.shape[:2]
        cam = _DepthCameraSpecC(
            width=w,
            height=h,
            stride_px=max(1, int(stride_px)),
            fx=float(frame.fx),
            fy=float(frame.fy),
            cx=float(frame.cx),
            cy=float(frame.cy),
            z_sign=float(frame.z_sign),
            cam_rot=(ctypes.c_float * 9)(*[float(v) for v in frame.cam_rot]),
            cam_pos=(ctypes.c_float * 3)(*[float(v) for v in frame.cam_pos]),
        )
        ws_min = (ctypes.c_float * 3)(*[float(v) for v in profile.workspace_min_m])
        ws_max = (ctypes.c_float * 3)(*[float(v) for v in profile.workspace_max_m])
        cur_c = np.ascontiguousarray(cur_arm_caps, dtype=np.float32).reshape(-1, 7)
        qry_c = np.ascontiguousarray(query_caps, dtype=np.float32).reshape(-1, 7)
        if qry_c.shape[0] == 0:
            raise ValueError("query_caps must contain at least one capsule")

        cur_ptr = cur_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if cur_c.shape[0] > 0 else None
        excl_ptr: Any = None
        n_excl = 0
        excl_arr: np.ndarray | None = None
        if exclude_aabbs is not None and len(exclude_aabbs) > 0:
            excl_arr = np.ascontiguousarray(exclude_aabbs, dtype=np.float32).reshape(-1, 6)
            excl_ptr = excl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            n_excl = int(excl_arr.shape[0])

        worst_idx = ctypes.c_int32(-1)
        min_d = float(
            self._lib.fulcrum_check_capsules_against_depth_cloud(
                depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(cam),
                ws_min,
                ws_max,
                float(table_z),
                float(robot_pad_m),
                cur_ptr,
                int(cur_c.shape[0]),
                qry_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(qry_c.shape[0]),
                excl_ptr,
                n_excl,
                ctypes.byref(worst_idx),
            )
        )
        return min_d, int(worst_idx.value)


class PlatformAdapter(ABC):
    """Unified platform interface `Omega_kappa` implemented by Fulcrum SHM, LIBERO, and real robots."""

    @property
    @abstractmethod
    def profile(self) -> RobotProfile:
        raise NotImplementedError

    @abstractmethod
    def capture_rgbd(self, camera: str = "overhead_cam", width: int = 320, height: int = 240) -> RgbdFrame:
        raise NotImplementedError

    @abstractmethod
    def observe_world(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def check_success(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError
