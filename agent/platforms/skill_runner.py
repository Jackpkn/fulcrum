"""Runs Rust skill programs (`fulcrum-control` `skills::program`) on the LIBERO adapter.

The Rust program makes every decision and requests one primitive at a time; this module only
executes each primitive with the adapter's existing motion/perception methods and reports the
outcome plus a fresh arm reading. Platform-specific execution lives here; skill logic does not.
"""

from __future__ import annotations

from agent.telemetry.control import skill_next

import ctypes
import dataclasses
from functools import lru_cache
import json
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from agent.platforms.base import NATIVE_LIB, native_lib_path
from agent.platforms.fk_swept_guard import build_held_payload_local_capsules
from agent.platforms.wrist_roll import wrist_roll
from agent.platforms.opening import measure_opening
from agent.platforms.rgbd_geometry import (
    build_ee_rot,
    cap_profile,
    drop_capsule_points,
    frame_points_world,
    leading_face_offset,
    measure_receptacle_floor_z,
)
from agent.platforms.scene_change import SceneRef, arrival
from agent.platforms.wrist_servo import compute_wrist_servo_xy_correction

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter

MAX_PRIMITIVES = 200
CAP_ROBOT_PAD_M = 0.003  # depth points this close to a robot capsule surface are the robot's
_LIMIT_KWARGS = {"check_slip": "check_mid_transit_slip"}  # hard stop against a program that never terminates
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
        n = skill_next(self._lib.fulcrum_skill_next, self._h,
                       None if outcome is None else _dumps(outcome), self._buf, _OUT_CAP)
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
        "slip": bool(adapter._mid_transit_slip),
        "grip_site_m": [float(v) for v in adapter._env.env.sim.data.site_xpos[adapter._grip_site_id]],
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
    dofs = np.asarray(adapter._env.env.robots[adapter._robot_index]._ref_joint_vel_indexes)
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


def _execute(adapter: LiberoAdapter, prim: dict[str, Any], target_label: str | None, ctx: dict[str, Any]) -> dict[str, Any]:
    """Run one primitive; return its `PrimitiveResult`. `ctx` holds per-run platform state (payload model)."""
    op = prim["op"]
    if op in _CARRY_OPS:
        return _CARRY_OPS[op](adapter, prim, ctx)
    if op == "clear_held":
        adapter._clear_held_state()
    elif op == "set_held":
        _apply_held(adapter, {k: v for k, v in prim.items() if k != "op"})
    elif op == "phase":
        adapter._set_audit_context(active_target=target_label, phase=str(prim["name"]))
    elif op == "set_aperture":
        # This simulator integrates the sign of the command. Pulse and
        # settle before measuring again so damping cannot mimic a grasp.
        width = float(prim["width_m"])
        for _ in range(4):
            err = adapter._jaw_width_m() - width
            if abs(err) <= 0.005:
                break
            for cmd in [np.sign(err), 0., 0., 0., 0.]:
                if not adapter._step_env(np.array([0., 0., 0., 0., 0., 0., cmd])):
                    break
        adapter._gripper_cmd = 0.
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
        if "released" in ctx:
            from agent.platforms.release_view import release_view
            ctx["wrist"] = release_view(adapter, ctx.pop("released"))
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
    elif op == "wrist_roll":
        reached, stalled = wrist_roll(adapter, float(prim["delta_yaw_rad"]), float(prim["press_n"]))
        return {"kind": "motion", "reached": bool(reached), "stalled": bool(stalled)}
    elif op == "measure_cap":
        # The robot's own points (hands, fingers, held cap) are not the bottle: drop every arm's capsules first
        # (in a two-arm scene the other arm may be holding the bottle right below the cap).
        robot_caps = adapter._all_arm_capsules(include_fingers=True)
        cap = cap_profile(
            drop_capsule_points(frame_points_world(_capture(adapter)), robot_caps, CAP_ROBOT_PAD_M),
            np.asarray(prim["center_xy"], dtype=np.float64),
            float(prim["search_radius_m"]),
            adapter._table_z,
        )
        return {"kind": "cap", **cap}
    elif op == "move_to":
        extra = {_LIMIT_KWARGS.get(k, k): v for k, v in prim.get("limits", {}).items() if v is not None}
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
    adapter: LiberoAdapter,
    name: str,
    program_input: dict[str, Any],
    *,
    target_label: str | None,
    scene_ref: SceneRef | None = None,
) -> dict[str, Any]:
    """Drive a Rust skill program to its terminal step (`done` / `fail` / `restart` / `delegate`)."""
    prog = _Program(name, program_input)
    ctx: dict[str, Any] = {"payload_local": None, "scene_ref": scene_ref}
    try:
        step = prog.next(None)
        for _ in range(MAX_PRIMITIVES):
            if step["step"] != "do":
                if step["step"] == "done" and ctx.get("wrist"):
                    step["report"]["_wrist"] = ctx["wrist"]
                if step["step"] == "done" and ctx.get("used_wrist"):
                    step["report"]["verification_view"] = "wrist"
                return step
            result = _execute(adapter, step["primitive"], target_label, ctx)
            step = prog.next({"arm": _arm(adapter), "result": result})
        raise RuntimeError(f"Rust skill program {name!r} exceeded {MAX_PRIMITIVES} primitives")
    finally:
        prog.close()


# ---------------------------------------------------------------------------------------------
# Carry / place primitives (held payload, receptacles, composition, tracked-object bookkeeping)
# ---------------------------------------------------------------------------------------------


def _done(**_: Any) -> dict[str, Any]:
    return {"kind": "done"}


def _audit(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if prim["supports"]:
        adapter._set_audit_context(
            active_target=prim["target"], active_supports=adapter._active_support_labels, phase=str(prim["phase"])
        )
    else:
        adapter._set_audit_context(active_target=prim["target"], phase=str(prim["phase"]))
    return _done()


def _clear_slip(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    adapter._mid_transit_slip = False
    return _done()


def _attach_payload(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    rim = prim.get("rim_offset_xy")
    ctx["payload_local"] = build_held_payload_local_capsules(
        adapter._ee_pos(),
        adapter._ee_rot(),
        np.asarray(prim["center"], dtype=np.float64),
        adapter._held_half_extents,
        rim_offset_xy=None if rim is None else np.asarray(rim, dtype=np.float64),
    )
    return _done()


def _check_carry(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    cur_rot = adapter._ee_rot()
    end_rot = _wrist_rot(prim["end"])
    kw: dict[str, Any] = {"payload_local": ctx["payload_local"]}
    if prim["descent"]:
        kw = {"waypoints_rot": [cur_rot, end_rot], "payload_local": None, "current_payload_mask": ctx["payload_local"]}
    res = adapter._get_fk_guard().check_so3_trajectory(
        adapter._rgbd,
        adapter._last_ov_frame,
        adapter.profile,
        table_z=adapter._table_z,
        waypoints_pos=[np.asarray(w, dtype=np.float64) for w in prim["waypoints"]],
        rot_start=cur_rot,
        rot_end=end_rot,
        tags=adapter._tags,
        clusters=adapter._last_clusters,
        exclude_labels=list(prim["exclude"]),
        n_samples=int(prim["n_samples"]),
        min_clearance_m=float(prim["min_clearance_m"]),
        **kw,
    )
    session = getattr(adapter, "_motion_session", None)
    if session is not None and prim.get("route_id") is not None:
        session.record["sweeps"].append({"id":prim["route_id"], "path":prim["waypoints"], "ok":bool(res.get("ok"))})
        if res.get("ok"):
            session.record["route_id"] = prim["route_id"]
    return {"kind": "path_check", "ok": bool(res.get("ok")), "detail": json.loads(json.dumps(res, default=_json_default))}


def _carry_waypoints(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    reached, stalled = adapter._move_blended_waypoints(
        [np.asarray(w, dtype=np.float64) for w in prim["waypoints"]],
        **_wrist_kwargs(prim["wrist"]),
        exclude_labels=list(prim["exclude"]),
        payload_local=ctx["payload_local"],
        tol_m=float(prim["tol_m"]),
        check_mid_transit_slip=True,
    )
    return {"kind": "motion", "reached": bool(reached), "stalled": bool(stalled)}


def _hover_clusters(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Depth clusters below the hovering hand, fingers masked (the held plate shows up as one of them)."""
    ov_hover = _capture(adapter)
    adapter._last_ov_frame = ov_hover
    cur_caps, cap_names, _ = adapter._get_fk_guard().live_capsules()
    finger_idx = [idx for idx, nm in enumerate(cap_names) if "finger" in nm.lower()]
    finger_caps = cur_caps[finger_idx] if finger_idx else cur_caps[-2:]
    prof = adapter.profile
    ws_max = (prof.workspace_max_m[0], prof.workspace_max_m[1], float(adapter._ee_pos()[2]) + 0.012)
    hover_prof = dataclasses.replace(prof, workspace_max_m=ws_max)
    _, clusters = adapter._rgbd.extract_multiview_clusters(
        [ov_hover], hover_prof, cur_arm_caps=finger_caps, stride_px=2, voxel_size_m=0.007, robot_pad_m=0.012
    )
    views = [
        {"centroid": [float(v) for v in c["centroid"][:3]], "half_extents": [float(v) for v in c["half_extents"][:3]]}
        for c in clusters
    ]
    return {"kind": "clusters", "clusters": views}


def _corridor_top_z(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    pts = frame_points_world(_capture(adapter))
    horiz = np.asarray(prim["horiz"], dtype=np.float64)
    rel = pts - np.asarray(prim["start"], dtype=np.float64)
    along = rel @ horiz
    lateral = np.abs(rel @ np.array([-horiz[1], horiz[0], 0.0]))
    radius = float(prim["radius_m"])
    hit = (along >= 0.0) & (along <= float(prim["span_m"]) + radius) & (lateral <= radius)
    hit &= (pts[:, 2] > adapter._table_z + 0.005) & (pts[:, 2] < float(prim["z_max"]))
    value = float(np.percentile(pts[hit, 2], 98.0)) if int(hit.sum()) >= 10 else None
    return {"kind": "measured", "value": value}


def _receptacle_floor(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    value = measure_receptacle_floor_z(
        _capture(adapter), list(prim["center"]), list(prim["half_extents"]), float(prim["yaw_rad"]), adapter._table_z
    )
    return {"kind": "measured", "value": value}


def _receptacle_opening(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    pts = frame_points_world(_capture(adapter))
    return {"kind": "opening", "value": measure_opening(pts, prim["center"], prim["half_extents"], adapter._table_z)}


def _run_skill(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    out = adapter.execute_skill(str(prim["name"]), dict(prim["args"]))
    if prim["name"] == "place":
        ctx["release_view"] = out.pop("_wrist", None)
    bottom = adapter._held_bottom_below_ee
    return {
        "kind": "skill_output",
        "output": json.loads(json.dumps(out, default=_json_default)),
        "held_bottom_below_ee_m": None if bottom is None else float(bottom),
    }


def _set_supports(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    adapter._active_support_labels = {str(v) for v in prim["labels"]}
    return _done()


def _read_tags(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    def view(lbl: str) -> dict[str, Any] | None:
        m = adapter._tags.get(lbl)
        if m is None:
            return None
        return {
            "pos_world": [float(v) for v in m["pos_world"][:3]],
            "half_extents": [float(v) for v in m["half_extents"][:3]],
            "visibility": m.get("visibility"),
        }

    labels = prim["labels"]
    readings = [view(str(lbl)) for lbl in labels]
    if len(labels) == 2 and all(readings):
        item, support = readings
        if (item["visibility"] == "Merged"
                and support["visibility"] in ("Visible", "Merged")
                and "_pending_release" in adapter._tags[labels[0]]):
            from agent.platforms.release_view import exposed_load

            pos = exposed_load(getattr(adapter, "_last_ov_frame", None),
                               adapter._tags[labels[0]], support, _lib())
            if pos is not None:
                readings = [dict(item, pos_world=pos, visibility="Visible"),
                            dict(support, visibility="Visible")]
    # Expire the initial wrist fit on the first verification, even when
    # contradicted by a live reading. Later checks need a new capture.
    evidence = ctx.pop("release_view", None) if len(labels) == 2 else None
    if (evidence is None and len(labels) == 2 and all(readings)
            and ctx.get("release_subject") == labels[0]
            and readings[0]["visibility"] in ("Merged", "Occluded")
            and readings[1]["visibility"] in ("Visible", "Merged")
            and callable(getattr(adapter, "_capture_masked_wrist_rgbd", None))):
        from agent.platforms.release_view import release_view

        evidence = release_view(adapter, labels[0], support_label=labels[1])
    # This observation is scoped to one verification. Never resurrect a
    # missing track or replace a contradictory current pose in the map.
    if evidence and len(labels)==2 and set(labels)==set(evidence) and all(readings):
        item, support = readings
        if (item["visibility"] in ("Merged", "Occluded") and support["visibility"] in ("Visible","Merged")
                and np.linalg.norm(np.subtract(support["pos_world"][:2], evidence[labels[1]]["pos_world"][:2])) < .025):
            readings = [evidence[k] for k in labels]
            ctx["used_wrist"] = True
    ref = ctx.get("scene_ref")
    if (ref is not None and "release_xyz" in ctx and ctx.get("release_subject") == labels[0]
            and len(labels) == 2 and all(readings) and any(t["visibility"] != "Visible" for t in readings)):
        robot = adapter._all_arm_capsules(include_fingers=True)
        found = arrival(ref, adapter._last_ov_frame, robot, ctx["release_xyz"])
        readings = [dict(readings[0], arrival=found), readings[1]]
    return {"kind": "tags", "tags": readings}


def _hint_release(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    tag = adapter._tags[str(prim["label"])]
    ctx["release_subject"] = str(prim["label"])
    ctx["release_xyz"] = [float(v) for v in prim["xyz"][:3]]
    tag["_release_hint"] = prim["xyz"]
    return _done()


def _mark_settled(adapter: LiberoAdapter, prim: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ctx["released"] = prim["label"]
    aud = adapter._contact_auditor
    if adapter._active_support_labels and aud is not None:
        released = adapter._held_audit_phys_target or adapter._resolve_audit_label(prim["label"], prim["release_xyz"])
        if released is not None:
            aud.mark_settled_in_stack(released)
        for sup_lbl in adapter._active_support_labels:
            phys_sup = adapter._resolve_audit_label(sup_lbl)
            if phys_sup is not None:
                aud.mark_settled_in_stack(phys_sup)
    adapter._held_audit_phys_target = None
    return _done()


_CARRY_OPS = {
    "audit": _audit,
    "clear_slip": _clear_slip,
    "attach_payload": _attach_payload,
    "check_carry": _check_carry,
    "carry_waypoints": _carry_waypoints,
    "hover_clusters": _hover_clusters,
    "corridor_top_z": _corridor_top_z,
    "receptacle_floor": _receptacle_floor,
    "receptacle_opening": _receptacle_opening,
    "run_skill": _run_skill,
    "set_supports": _set_supports,
    "read_tags": _read_tags,
    "hint_release": _hint_release,
    "mark_settled": _mark_settled,
}
