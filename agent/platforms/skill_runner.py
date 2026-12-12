"""Runs Rust skill programs (`fulcrum-control` `skills::program`) on the LIBERO adapter.

The Rust program makes every decision and requests one primitive at a time; this module only
executes each primitive with the adapter's existing motion/perception methods and reports the
outcome plus a fresh arm reading. Platform-specific execution lives here; skill logic does not.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import json
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from agent.platforms.base import NATIVE_LIB, native_lib_path
from agent.platforms.rgbd_geometry import build_ee_rot, frame_points_world, leading_face_offset
from agent.platforms.wrist_servo import compute_wrist_servo_xy_correction

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter

MAX_PRIMITIVES = 200  # hard stop against a program that never terminates
_OUT_CAP = 1 << 16


@lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(native_lib_path(NATIVE_LIB)))
    lib.fulcrum_skill_start.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.fulcrum_skill_start.restype = ctypes.c_void_p
    lib.fulcrum_skill_next.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.fulcrum_skill_next.restype = ctypes.c_int32
    lib.fulcrum_skill_free.argtypes = [ctypes.c_void_p]
    return lib


def _json_default(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"not JSON serializable: {type(v).__name__}")


def _dumps(v: Any) -> bytes:
    return json.dumps(v, default=_json_default).encode()


class _Program:
    def __init__(self, name: str, program_input: dict[str, Any]) -> None:
        self._lib = _lib()
        self._buf = ctypes.create_string_buffer(_OUT_CAP)
        self._h = self._lib.fulcrum_skill_start(name.encode(), _dumps(program_input), self._buf, _OUT_CAP)
        if not self._h:
            raise RuntimeError(f"Rust skill program {name!r} failed to start: {self._buf.value.decode()}")

    def next(self, outcome: dict[str, Any] | None) -> dict[str, Any]:
        n = self._lib.fulcrum_skill_next(self._h, None if outcome is None else _dumps(outcome), self._buf, _OUT_CAP)
        if n <= 0:
            raise RuntimeError(f"Rust skill program step failed (code {n})")
        return json.loads(self._buf.value.decode())

    def close(self) -> None:
        if self._h:
            self._lib.fulcrum_skill_free(self._h)
            self._h = None


def _arm(adapter: LiberoAdapter) -> dict[str, Any]:
    return {
        "ee_pos": [float(v) for v in adapter._ee_pos()],
        "ee_yaw": float(adapter._ee_yaw()),
        "jaw_width_m": float(adapter._jaw_width_m()),
    }


def _wrist_kwargs(w: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_yaw_rad": w.get("yaw_rad"),
        "target_tilt_deg": w.get("tilt_deg"),
        "target_tilt_dir_rad": float(w.get("tilt_dir_rad", 0.0)),
    }


def _apply_held(adapter: LiberoAdapter, h: dict[str, Any]) -> None:
    if "label" in h:
        adapter._held_label = h["label"]
    if "rim_offset_xy" in h:
        adapter._held_rim_offset_xy = np.asarray(h["rim_offset_xy"], dtype=np.float64)
    if "rolling" in h:
        adapter._held_rolling = bool(h["rolling"])
    if "payload_mass_kg" in h:
        adapter._held_payload_mass_kg = float(h["payload_mass_kg"])
    if "half_extents" in h:
        adapter._held_half_extents = [float(v) for v in h["half_extents"]]
    if "bottom_below_ee_m" in h:
        adapter._held_bottom_below_ee = float(h["bottom_below_ee_m"])
    if "initial_jaw_width_m" in h:
        adapter._held_initial_jaw_w = float(h["initial_jaw_width_m"])
    if "plate_scoop" in h:
        yaw, tilt, tilt_dir, ox, oy = (float(v) for v in h["plate_scoop"])
        adapter._held_plate_scoop = (yaw, tilt, tilt_dir, np.array([ox, oy], dtype=np.float64))


def _wrist_rot(w: dict[str, Any]) -> np.ndarray:
    return build_ee_rot(float(w["yaw_rad"]), float(w.get("tilt_deg") or 0.0), float(w.get("tilt_dir_rad", 0.0)))


def _external_joint_torques(adapter: LiberoAdapter) -> dict[str, Any]:
    """Arm external joint torques and EE Jacobian: the simulator's analogue of a torque-sensing arm.

    `tau_ext = M qacc + bias - actuator - passive - joint_friction` is the generalized force the
    environment (the held load) applies to the arm joints. Rust turns it into the payload mass.
    """
    sim = adapter._env.env.sim
    m, d = sim.model._model, sim.data._data
    dofs = np.asarray(adapter._env.env.robots[0]._ref_joint_vel_indexes)
    m_qacc = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, m_qacc, d.qacc)
    friction = np.zeros(m.nv)
    rows = d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    np.add.at(friction, d.efc_id[: d.nefc][rows], d.efc_force[: d.nefc][rows])
    tau = m_qacc + d.qfrc_bias - d.qfrc_actuator - d.qfrc_passive - friction
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, adapter._grip_site_id)
    jac = np.vstack([jacp[:, dofs], jacr[:, dofs]])
    return {"kind": "joint_torques", "tau_ext": tau[dofs].tolist(), "jacobian": jac.reshape(-1).tolist()}


def _capture(adapter: LiberoAdapter) -> Any:
    return adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)


def _overhead_points(adapter: LiberoAdapter, prim: dict[str, Any]) -> dict[str, Any]:
    pts = frame_points_world(_capture(adapter))
    u = np.asarray(prim["dir"], dtype=np.float64)
    rel = pts - np.asarray(prim["origin"], dtype=np.float64)
    t = rel @ u
    lateral = np.abs(rel @ np.array([-u[1], u[0], 0.0], dtype=np.float64))
    hit = (t > 0.0) & (t <= float(prim["max_t_m"])) & (lateral <= float(prim["half_width_m"]))
    hit &= rel[:, 2] >= float(prim["min_dz_m"])
    count = int(hit.sum())
    return {"kind": "overhead", "count": count, "t_p2": float(np.percentile(t[hit], 2.0)) if count else None}


def _check_path(adapter: LiberoAdapter, prim: dict[str, Any]) -> dict[str, Any]:
    wrists = prim.get("wrists")
    res = adapter._get_fk_guard().check_so3_trajectory(
        adapter._rgbd,
        adapter._last_ov_frame,
        adapter.profile,
        table_z=adapter._table_z,
        waypoints_pos=[np.asarray(w, dtype=np.float64) for w in prim["waypoints"]],
        waypoints_rot=None if wrists is None else [_wrist_rot(w) for w in wrists],
        rot_start=_wrist_rot(prim["start"]),
        rot_end=_wrist_rot(prim["end"]),
        tags=adapter._tags,
        clusters=adapter._last_clusters,
        exclude_labels=list(prim["exclude"]),
        n_samples=int(prim["n_samples"]),
        min_clearance_m=float(prim["min_clearance_m"]),
    )
    detail = json.loads(json.dumps(res, default=_json_default))
    return {"kind": "path_check", "ok": bool(res.get("ok")), "detail": detail}


def _execute(adapter: LiberoAdapter, prim: dict[str, Any], target_label: str | None) -> dict[str, Any]:
    """Run one primitive; return its `PrimitiveResult`."""
    op = prim["op"]
    if op == "clear_held":
        adapter._clear_held_state()
    elif op == "set_held":
        _apply_held(adapter, {k: v for k, v in prim.items() if k != "op"})
    elif op == "phase":
        adapter._set_audit_context(active_target=target_label, phase=str(prim["name"]))
    elif op == "grip":
        adapter._set_gripper(bool(prim["closed"]), int(prim["settle_steps"]))
    elif op == "plan_transit":
        wps, min_d, worst = adapter._plan_transit_waypoints(
            (float(prim["xy"][0]), float(prim["xy"][1])), float(prim["hover_z"]), exclude_labels=list(prim["exclude"])
        )
        return {
            "kind": "transit",
            "waypoints": None if wps is None else [[float(v) for v in w] for w in wps],
            "min_clearance_m": float(min_d),
            "worst_link": str(worst),
        }
    elif op == "move_waypoints":
        reached, stalled = adapter._move_blended_waypoints(
            [np.asarray(w, dtype=np.float64) for w in prim["waypoints"]],
            exclude_labels=list(prim["exclude"]),
            **_wrist_kwargs(prim["wrist"]),
        )
        return {"kind": "motion", "reached": bool(reached), "stalled": bool(stalled)}
    elif op == "capture_scene":
        adapter._last_ov_frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    elif op == "check_path":
        return _check_path(adapter, prim)
    elif op == "idle":
        adapter._set_audit_context(active_target=None, phase="idle")
    elif op == "observe_world":
        adapter.observe_world()
    elif op == "record_frame":
        adapter._record_current_frame(force=True)
    elif op == "face_offset":
        value = leading_face_offset(
            _capture(adapter),
            np.asarray(prim["anchor"], dtype=np.float64),
            np.asarray(prim["dir"], dtype=np.float64),
            lead_in_m=float(prim["lead_in_m"]),
            reach_m=float(prim["reach_m"]),
        )
        return {"kind": "measured", "value": value}
    elif op == "overhead_points":
        return _overhead_points(adapter, prim)
    elif op == "capsules_at_pose":
        caps, names = adapter._get_fk_guard().capsules_at_pose(np.asarray(prim["xyz"], dtype=np.float64), _wrist_rot(prim["wrist"]))
        return {"kind": "capsules", "caps": np.asarray(caps, dtype=np.float64).tolist(), "names": list(names)}
    elif op == "measure_payload":
        return _external_joint_torques(adapter)
    elif op == "move_to":
        extra = {k: v for k, v in prim.get("limits", {}).items() if v is not None}
        reached, stalled = adapter._move_cartesian(
            np.asarray(prim["xyz"], dtype=np.float64),
            allow_contact_stall=bool(prim["allow_contact_stall"]),
            **_wrist_kwargs(prim["wrist"]),
            **extra,
        )
        return {"kind": "motion", "reached": bool(reached), "stalled": bool(stalled)}
    elif op == "wrist_servo":
        cur_caps, _, _ = adapter._get_fk_guard().live_capsules()
        corr, info = compute_wrist_servo_xy_correction(
            adapter._rgbd,
            adapter._capture_masked_wrist_rgbd(),
            adapter.profile,
            expected_xyz=np.asarray(prim["expected_xyz"], dtype=np.float64),
            cur_arm_caps=cur_caps,
            use_rim=bool(prim["use_rim"]),
        )
        return {
            "kind": "servo",
            "applied": bool(info.get("applied")),
            "correction_xy": [float(corr[0]), float(corr[1])],
            "info": json.loads(json.dumps(info, default=_json_default)),
        }
    else:
        raise ValueError(f"Unknown skill primitive {op!r}")
    return {"kind": "done"}


def run_skill_program(
    adapter: LiberoAdapter, name: str, program_input: dict[str, Any], *, target_label: str | None
) -> dict[str, Any]:
    """Drive a Rust skill program to its terminal step (`done` / `fail` / `restart` / `delegate`)."""
    prog = _Program(name, program_input)
    try:
        step = prog.next(None)
        for _ in range(MAX_PRIMITIVES):
            if step["step"] != "do":
                return step
            result = _execute(adapter, step["primitive"], target_label)
            step = prog.next({"arm": _arm(adapter), "result": result})
        raise RuntimeError(f"Rust skill program {name!r} exceeded {MAX_PRIMITIVES} primitives")
    finally:
        prog.close()
