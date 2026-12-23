"""Non-prehensile and articulated skills (`push`, `press`, `twist`, `pull_articulated`, `unscrew`) for `LiberoAdapter`.

Decisions run in the Rust contact skill programs (`fulcrum-control` `skills::contact_program`); this module
resolves the target and executes their primitives on LIBERO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import mujoco
import numpy as np

from agent.platforms.libero_pick_skill import _object_view, _pick_scene
from agent.platforms.rgbd_geometry import handle_bar_point
from agent.platforms.skill_runner import run_skill_program

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


def _handle_bar(adapter: LiberoAdapter, p: np.ndarray, label: str | None, args: dict[str, Any]) -> np.ndarray | None:
    """Grasp point on the handle bar standing proud of the drawer front."""
    box = adapter._tag_boxes.get(label or "")
    hint = args.get("pull_axis_hint")
    ax = None if hint is None else adapter._unit_vec(hint, 3)
    if box is None or ax is None:
        return p
    frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    bar = handle_bar_point(frame, box, ax, table_z=adapter._table_z)
    return bar


def _run_contact(
    adapter: LiberoAdapter,
    name: str,
    args: dict[str, Any],
    label_key: str = "label",
    refine: Callable[[LiberoAdapter, np.ndarray, str | None, dict[str, Any]], np.ndarray | None] | None = None,
) -> dict[str, Any]:
    resolved = adapter._resolve_point(args, label_key)
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    label = str(args[label_key]) if args.get(label_key) is not None else None
    if refine is not None:
        p = refine(adapter, p, label, args)
        if p is None:
            return {"ok": False, "fault": {"kind": "HandleNotObserved"}}
    step = run_skill_program(
        adapter,
        name,
        {"point": [float(v) for v in p[:3]], "object": _object_view(obj), "scene": _pick_scene(adapter), "args": args},
        target_label=label,
    )
    if step["step"] != "done":
        return {"ok": False, "fault": step.get("fault", {"kind": "ProtocolError", "step": step["step"]})}
    return {**step["report"], "steps": adapter._total_steps}


def execute_push(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "push", args)


def execute_press(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "press", args)


def execute_twist(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "twist", args)


def execute_pull_articulated(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    if adapter._held_label is not None:
        return {"ok": False, "fault": {"kind": "GripperBusy"}}
    return _run_contact(adapter, "pull_articulated", args, "handle_label", refine=_handle_bar)


def _wrist_ccw_travel(adapter: LiberoAdapter) -> float:
    """Hand yaw the wrist can still add before its roll joint reaches its limit (from the robot model).

    The hand's yaw rate per unit of the roll joint is the z-angular row of the site Jacobian; the limit is
    the joint's range. The arm's other joints can also limit the turn: a blocked segment ends the travel.
    """
    env = adapter._env.env
    m, d = env.sim.model._model, env.sim.data._data
    joints=env.robots[adapter._robot_index].robot_joints
    if not joints:
        return 0.0
    # A robot can expose an explicit roll joint. Only use a serial
    # chain's distal joint as the fallback when it is actually a hinge.
    joint=getattr(adapter,"wrist_roll_joint",None) or joints[-1]
    if joint not in joints:
        return 0.0
    jid=int(m.joint(joint).id)
    if m.jnt_type[jid]!=mujoco.mjtJoint.mjJNT_HINGE:
        return 0.0
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, adapter._grip_site_id)
    rate = float(jacr[2, int(m.jnt_dofadr[jid])])
    q = float(d.qpos[int(m.jnt_qposadr[jid])])
    lo, hi = (float(v) for v in m.jnt_range[jid])
    if abs(rate) < 1e-6:
        return 0.0
    return (hi - q) / rate if rate > 0.0 else (q - lo) / -rate


def execute_unscrew(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    """Unscrew a cap. In a two-arm scene with the body not yet held, one arm first holds the body (the one on
    the far side from the cap's drop-off, +y) and the other, stiffened, turns the cap."""
    if adapter._arm_slots is None or args.get("body_held") or str(args.get("label")) not in adapter._tags:
        return _unscrew(adapter, args)
    from agent.platforms.two_arm_grasp import HOLD_KP, hold_with_reachable_arm

    held, _, turn_arm = hold_with_reachable_arm(adapter, str(args.get("label")), work_side_y=1.0)
    if not held.get("ok"):
        return held
    adapter.select_arm(turn_arm)
    adapter.set_driven_stiffness(HOLD_KP)
    try:
        return _unscrew(adapter, {**args, "body_held": True})
    finally:
        adapter.set_driven_stiffness(None)


def _unscrew(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    robot = {
        "wrist_ccw_travel_rad": _wrist_ccw_travel(adapter),
        "press_stiffness_n_per_m": float(np.asarray(adapter._robot().controller.kp).reshape(-1)[2]),
    }
    return _run_contact(adapter, "unscrew", {**args, **robot})
