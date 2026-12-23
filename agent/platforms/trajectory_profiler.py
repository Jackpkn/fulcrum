"""`ctypes` binding to the Rust smooth-motion timing in `fulcrum-control` (`motion.rs`).

All maths (minimum-jerk timing, corner blending, `SO(3)` slerp, payload time-stretch) lives in Rust;
this module only marshals numpy arrays across the C ABI.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from agent.platforms.base import NATIVE_LIB, native_lib_path

PAYLOAD_REF_MASS_KG = 0.22
CONTROL_FREQ_HZ = 20.0

_F64P = ctypes.POINTER(ctypes.c_double)


@lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(native_lib_path(NATIVE_LIB)))
    lib.fulcrum_plan_motion.argtypes = [_F64P, ctypes.c_uint32, _F64P, _F64P] + [ctypes.c_double] * 5 + [
        _F64P, _F64P, _F64P, ctypes.c_uint32,
    ]
    lib.fulcrum_plan_motion.restype = ctypes.c_int32
    lib.fulcrum_blend_corners.argtypes = [_F64P, ctypes.c_uint32, ctypes.c_double, _F64P, ctypes.c_uint32]
    lib.fulcrum_blend_corners.restype = ctypes.c_int32
    lib.fulcrum_payload_duration_scale.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.fulcrum_payload_duration_scale.restype = ctypes.c_double
    lib.fulcrum_estimate_payload_mass_kg.argtypes = [ctypes.c_double] * 3 + [ctypes.c_bool]
    lib.fulcrum_estimate_payload_mass_kg.restype = ctypes.c_double
    return lib


def _ptr(a: np.ndarray) -> ctypes._Pointer:
    return a.ctypes.data_as(_F64P)


def _packed(points: list[np.ndarray]) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))


def payload_duration_scale(payload_mass_kg: float) -> float:
    return float(_lib().fulcrum_payload_duration_scale(float(payload_mass_kg), PAYLOAD_REF_MASS_KG))


def estimate_payload_mass_kg(half_extents: list[float] | None, *, is_thin_plate: bool = False) -> float:
    he = list(half_extents or [])
    if len(he) < 3:
        return 0.28 if is_thin_plate else 0.0
    return float(_lib().fulcrum_estimate_payload_mass_kg(float(he[0]), float(he[1]), float(he[2]), bool(is_thin_plate)))


def build_blended_arc_points(waypoints: list[np.ndarray], *, blend_radius_m: float = 0.045) -> list[np.ndarray]:
    pts = _packed(waypoints)
    cap = 8 * len(pts) + 2
    out = np.zeros((cap, 3), dtype=np.float64)
    n = _lib().fulcrum_blend_corners(_ptr(pts), len(pts), float(blend_radius_m), _ptr(out), cap)
    if n <= 0:
        raise RuntimeError(f"fulcrum_blend_corners failed ({n}) for {len(pts)} waypoints")
    return list(out[:n])


class QuinticSlerpProfiler:
    """Precomputed `(pos, vel, rot)` reference per control step for an already-blended polyline."""

    def __init__(
        self,
        polyline: list[np.ndarray],
        rot_start: np.ndarray,
        rot_end: np.ndarray,
        *,
        nominal_speed_m_s: float = 0.42,
        payload_mass_kg: float = 0.0,
    ) -> None:
        pts = _packed(polyline)
        r0 = np.ascontiguousarray(rot_start, dtype=np.float64)
        r1 = np.ascontiguousarray(rot_end, dtype=np.float64)
        args = (_ptr(pts), len(pts), _ptr(r0), _ptr(r1), float(nominal_speed_m_s), CONTROL_FREQ_HZ,
                float(payload_mass_kg), PAYLOAD_REF_MASS_KG, 0.0)  # fmt: skip
        need = -_lib().fulcrum_plan_motion(*args, None, None, None, 0)
        if need <= 0:
            raise RuntimeError(f"fulcrum_plan_motion rejected input ({-need})")
        self._pos = np.zeros((need, 3), dtype=np.float64)
        self._vel = np.zeros((need, 3), dtype=np.float64)
        self._rot = np.zeros((need, 3, 3), dtype=np.float64)
        n = _lib().fulcrum_plan_motion(*args, _ptr(self._pos), _ptr(self._vel), _ptr(self._rot), need)
        if n != need:
            raise RuntimeError(f"fulcrum_plan_motion wrote {n} of {need} steps")
        self.horizon_steps = int(need)

    def sample(self, step_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = min(max(int(step_idx), 0), self.horizon_steps - 1)
        return self._pos[k], self._vel[k], self._rot[k]
