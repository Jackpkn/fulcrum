"""Core Platform Adapter contract (`T_k = Tool_k o (Phi, Psi) o Omega_kappa`) and native Rust/NEON
RGB-D perception binding (`libfulcrum_memory.dylib`).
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


class _RgbdClusterC(ctypes.Structure):
    _fields_ = [
        ("centroid", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("quat_world", ctypes.c_float * 4),
        ("mean_rgb", ctypes.c_float * 3),
        ("point_count", ctypes.c_uint32),
        ("has_rgb", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


def _default_memory_lib_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent.parent
    ext = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / f"{prefix}fulcrum_memory.{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Missing {prefix}fulcrum_memory.{ext}. Build with `cargo build --release` in {repo_root}."
    )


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
        clusters: list[dict[str, Any]] = []
        for i in range(max(0, n)):
            c = out_buf[i]
            entry: dict[str, Any] = {
                "cluster_id": i + 1,
                "point_count": int(c.point_count),
                "centroid": [round(float(v), 4) for v in c.centroid],
                "half_extents": [round(float(v), 4) for v in c.half_extents],
                "quat_world": [round(float(v), 5) for v in c.quat_world],
            }
            if c.has_rgb:
                entry["mean_rgb"] = [round(float(v), 4) for v in c.mean_rgb]
            clusters.append(entry)
        return float(table_z.value), clusters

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
