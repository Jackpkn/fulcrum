"""Direct ctypes FFI bridge into `libfulcrum_real2sim.dylib` (Rust compiler + C++ multi-thread MuJoCo)."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any

import numpy as np

from real2sim.models import SceneSpec


class NativeLibError(RuntimeError):
    """Raised explicitly on native compilation, dimension, or simulation failure."""


class _R2SVecMeta(ctypes.Structure):
    _fields_ = [
        ("num_envs", ctypes.c_int32),
        ("nq", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("nu", ctypes.c_int32),
        ("nbody", ctypes.c_int32),
        ("njnt", ctypes.c_int32),
        ("dt", ctypes.c_double),
    ]


def default_lib_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    for ext in ("dylib", "so"):
        cand = repo_root / "target" / "release" / f"libfulcrum_real2sim.{ext}"
        if cand.is_file():
            return cand
    raise NativeLibError(
        "Built `libfulcrum_real2sim` shared library not found in target/release/. "
        "Run `cargo build --release -p fulcrum-real2sim` first."
    )


class NativeLibrary:
    def __init__(self, lib_path: Path | None = None) -> None:
        resolved = lib_path or default_lib_path()
        if not resolved.is_file():
            raise NativeLibError(f"Shared library missing at {resolved}")
        self.lib = ctypes.CDLL(str(resolved))
        self._bind()

    def _bind(self) -> None:
        L = self.lib
        L.r2s_compile_scene_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        L.r2s_compile_scene_json.restype = ctypes.c_void_p

        L.r2s_sample_variant_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        L.r2s_sample_variant_json.restype = ctypes.c_void_p

        L.r2s_free_cstr.argtypes = [ctypes.c_void_p]
        L.r2s_free_cstr.restype = None

        L.r2s_pool_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        L.r2s_pool_create.restype = ctypes.c_void_p

        L.r2s_pool_destroy.argtypes = [ctypes.c_void_p]
        L.r2s_pool_destroy.restype = None

        L.r2s_pool_meta.argtypes = [ctypes.c_void_p, ctypes.POINTER(_R2SVecMeta)]
        L.r2s_pool_meta.restype = ctypes.c_int32

        L.r2s_pool_reset.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.r2s_pool_reset.restype = ctypes.c_int32

        L.r2s_pool_body_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.r2s_pool_body_id.restype = ctypes.c_int32

        L.r2s_pool_geom_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.r2s_pool_geom_id.restype = ctypes.c_int32

        L.r2s_pool_joint_qpos_adr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.r2s_pool_joint_qpos_adr.restype = ctypes.c_int32

        L.r2s_pool_set_body_mass.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
        ]
        L.r2s_pool_set_body_mass.restype = ctypes.c_int32

        L.r2s_pool_set_geom_friction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
        ]
        L.r2s_pool_set_geom_friction.restype = ctypes.c_int32

        L.r2s_pool_set_body_friction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
        ]
        L.r2s_pool_set_body_friction.restype = ctypes.c_int32

        L.r2s_pool_set_joint_damping.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_double,
        ]
        L.r2s_pool_set_joint_damping.restype = ctypes.c_int32

        L.r2s_pool_set_body_pose.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.r2s_pool_set_body_pose.restype = ctypes.c_int32

        L.r2s_pool_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.r2s_pool_step.restype = ctypes.c_int32

        L.r2s_pool_read_state.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.r2s_pool_read_state.restype = ctypes.c_int32


class NativeSceneCompiler:
    def __init__(self, native: NativeLibrary | None = None) -> None:
        self._native = native or NativeLibrary()

    def compile_xml(self, spec: SceneSpec, *, seed: int | None = None) -> str:
        payload = json.dumps(spec.to_dict()).encode("utf-8")
        err = ctypes.create_string_buffer(1024)
        ptr = self._native.lib.r2s_compile_scene_json(
            payload, -1 if seed is None else int(seed), err, len(err)
        )
        if not ptr:
            raise NativeLibError(err.value.decode("utf-8", errors="replace") or "compile failed")
        try:
            return ctypes.string_at(ptr).decode("utf-8")
        finally:
            self._native.lib.r2s_free_cstr(ptr)

    def sample_variant_json(self, spec: SceneSpec, seed: int) -> str:
        if seed < 0:
            raise ValueError("seed must be >= 0")
        payload = json.dumps(spec.to_dict()).encode("utf-8")
        err = ctypes.create_string_buffer(1024)
        ptr = self._native.lib.r2s_sample_variant_json(payload, int(seed), err, len(err))
        if not ptr:
            raise NativeLibError(err.value.decode("utf-8", errors="replace") or "sample failed")
        try:
            return ctypes.string_at(ptr).decode("utf-8")
        finally:
            self._native.lib.r2s_free_cstr(ptr)


class NativeVecPool:
    """Zero-GIL C++17 parallel MuJoCo pool managed safely in Python."""

    def __init__(
        self,
        xml: str,
        num_envs: int,
        *,
        num_threads: int = 0,
        native: NativeLibrary | None = None,
    ) -> None:
        self._native = native or NativeLibrary()
        self._lib = self._native.lib
        err = ctypes.create_string_buffer(1024)
        self._pool = self._lib.r2s_pool_create(
            xml.encode("utf-8"), int(num_envs), int(num_threads), err, len(err)
        )
        if not self._pool:
            raise NativeLibError(err.value.decode("utf-8", errors="replace") or "create failed")

        meta = _R2SVecMeta()
        if self._lib.r2s_pool_meta(self._pool, ctypes.byref(meta)) != 0:
            self.close()
            raise NativeLibError("failed reading pool metadata")

        self.num_envs = int(meta.num_envs)
        self.nq = int(meta.nq)
        self.nv = int(meta.nv)
        self.nu = int(meta.nu)
        self.nbody = int(meta.nbody)
        self.njnt = int(meta.njnt)
        self.dt = float(meta.dt)

        self._qpos = np.zeros((self.num_envs, self.nq), dtype=np.float64)
        self._qvel = np.zeros((self.num_envs, self.nv), dtype=np.float64)
        self._xpos = np.zeros((self.num_envs, self.nbody, 3), dtype=np.float64)
        self._xquat = np.zeros((self.num_envs, self.nbody, 4), dtype=np.float64)
        self._forces = np.zeros(self.num_envs, dtype=np.float64)
        self._nans = np.zeros(self.num_envs, dtype=np.uint8)

    def body_id(self, name: str) -> int:
        bid = int(self._lib.r2s_pool_body_id(self._pool, name.encode("utf-8")))
        if bid < 0:
            raise NativeLibError(f"Unknown body name `{name}`")
        return bid

    def geom_id(self, name: str) -> int:
        gid = int(self._lib.r2s_pool_geom_id(self._pool, name.encode("utf-8")))
        if gid < 0:
            raise NativeLibError(f"Unknown geom name `{name}`")
        return gid

    def joint_qpos_adr(self, joint_name: str) -> int:
        adr = int(self._lib.r2s_pool_joint_qpos_adr(self._pool, joint_name.encode("utf-8")))
        if adr < 0:
            raise NativeLibError(f"Unknown joint name `{joint_name}`")
        return adr

    def reset(self, env_idx: int = -1) -> None:
        if self._lib.r2s_pool_reset(self._pool, int(env_idx)) != 0:
            raise NativeLibError(f"reset failed for env_idx={env_idx}")
        if env_idx < 0:
            self._forces.fill(0.0)
        else:
            self._forces[env_idx] = 0.0

    def apply_variant(self, env_idx: int, support_name: str, variant: dict[str, Any]) -> None:
        sgid = self.geom_id(f"{support_name}_geom")
        if self._lib.r2s_pool_set_geom_friction(self._pool, env_idx, sgid, float(variant["support_friction"])) != 0:
            raise NativeLibError("failed applying support_friction")
        for ov in variant["objects"]:
            oid = ov["object_id"]
            bid = self.body_id(oid)
            if self._lib.r2s_pool_set_body_mass(self._pool, env_idx, bid, float(ov["mass_kg"])) != 0:
                raise NativeLibError(f"failed setting mass for {oid}")
            if self._lib.r2s_pool_set_body_friction(self._pool, env_idx, bid, float(ov["friction"])) != 0:
                raise NativeLibError(f"failed setting friction for {oid}")
            free_adr = int(self._lib.r2s_pool_joint_qpos_adr(self._pool, f"{oid}_free".encode("utf-8")))
            if free_adr >= 0:
                xyz_arr = (ctypes.c_double * 3)(*(float(x) for x in ov["pos_xyz"]))
                quat_arr = (ctypes.c_double * 4)(*(float(q) for q in ov["quat_wxyz"]))
                if self._lib.r2s_pool_set_body_pose(self._pool, env_idx, free_adr, xyz_arr, quat_arr) != 0:
                    raise NativeLibError(f"failed setting pose for {oid}")
            if ov.get("joint_damping"):
                jname, damp = ov["joint_damping"]
                if self._lib.r2s_pool_set_joint_damping(self._pool, env_idx, str(jname).encode("utf-8"), float(damp)) != 0:
                    raise NativeLibError(f"failed setting joint damping for {jname}")

    def step(self, actions: np.ndarray, substeps: int = 5) -> dict[str, np.ndarray]:
        arr = np.ascontiguousarray(actions, dtype=np.float64)
        expected = (self.num_envs, self.nu)
        if arr.shape != expected:
            raise NativeLibError(f"Expected action shape {expected}, got {arr.shape}")
        act_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if self.nu > 0 else None
        rc = self._lib.r2s_pool_step(
            self._pool,
            act_ptr,
            int(substeps),
            self._forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._nans.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise NativeLibError("r2s_pool_step failed")
        if np.any(self._nans):
            bad = np.where(self._nans != 0)[0].tolist()
            raise NativeLibError(f"Non-finite state detected in envs: {bad}")
        return self.read_state()

    def read_state(self) -> dict[str, np.ndarray]:
        rc = self._lib.r2s_pool_read_state(
            self._pool,
            self._qpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if self.nq > 0 else None,
            self._qvel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if self.nv > 0 else None,
            self._xpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if self.nbody > 0 else None,
            self._xquat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if self.nbody > 0 else None,
        )
        if rc != 0:
            raise NativeLibError("r2s_pool_read_state failed")
        return {
            "qpos": self._qpos.copy(),
            "qvel": self._qvel.copy(),
            "body_xpos": self._xpos.copy(),
            "body_xquat": self._xquat.copy(),
            "max_contact_force": self._forces.copy(),
        }

    def close(self) -> None:
        if getattr(self, "_pool", None):
            self._lib.r2s_pool_destroy(self._pool)
            self._pool = None

    def __del__(self) -> None:
        self.close()
