"""Non-prehensile and articulated skills (`push`, `press`, `twist`, `pull_articulated`, `unscrew`, `screw_on`) for
`LiberoAdapter`.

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


def _handle_bar(adapter: LiberoAdapter, p: np.ndarray, label: str | None, args: dict[str, Any]) -> np.ndarray:
    """Grasp point on the handle bar standing proud of the drawer front (falls back to the tag centre)."""
    box = adapter._tag_boxes.get(label or "")
    hint = args.get("pull_axis_hint")
    ax = None if hint is None else adapter._unit_vec(hint, 3)
    if box is None or ax is None:
        return p
    frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    bar = handle_bar_point(frame, box, ax)
    return p if bar is None else bar


def _run_contact(
    adapter: LiberoAdapter,
    name: str,
    args: dict[str, Any],
    label_key: str = "label",
    refine: Callable[[LiberoAdapter, np.ndarray, str | None, dict[str, Any]], np.ndarray] | None = None,
) -> dict[str, Any]:
    resolved = adapter._resolve_point(args, label_key)
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    label = str(args[label_key]) if args.get(label_key) is not None else None
    if refine is not None:
        p = refine(adapter, p, label, args)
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
    return _run_contact(adapter, "pull_articulated", args, "handle_label", refine=_handle_bar)


def _wrist_travel(adapter: LiberoAdapter) -> tuple[float, float]:
    """Hand yaw the wrist can still add counter-clockwise and clockwise before its roll joint reaches a limit.

    The hand's yaw rate per unit of the roll joint is the z-angular row of the site Jacobian; the limits are
    the joint's range (both from the robot model). The arm's other joints can also limit the turn: a blocked
    segment ends the travel.
    """
    env = adapter._env.env
    m, d = env.sim.model._model, env.sim.data._data
    joint = env.robots[adapter._robot_index].robot_joints[6]  # the wrist roll joint of the 7-DOF arm
    jid = int(m.joint(joint).id)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, adapter._grip_site_id)
    rate = float(jacr[2, int(m.jnt_dofadr[jid])])
    q = float(d.qpos[int(m.jnt_qposadr[jid])])
    lo, hi = (float(v) for v in m.jnt_range[jid])
    if abs(rate) < 1e-6:
        return 0.0, 0.0
    up, down = (hi - q) / abs(rate), (q - lo) / abs(rate)
    return (up, down) if rate > 0.0 else (down, up)


def _wrist_ccw_travel(adapter: LiberoAdapter) -> float:
    return _wrist_travel(adapter)[0]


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
    out = _run_contact(adapter, "unscrew", {**args, **robot})
    if out.get("ok") and out.get("pitch_m"):
        # The thread's lead, felt while unscrewing: closing the same bottle uses it to recognise the click.
        adapter._thread_pitch_m = {**adapter._thread_pitch_m, str(args.get("label")): float(out["pitch_m"])}
    return out


def _holding_arm(adapter: LiberoAdapter) -> int | None:
    """An idle arm pinned closed on something (the body hold an earlier `unscrew` left in place)."""
    for idx, hold in (adapter._holds or {}).items():
        if idx != adapter._robot_index and hold.get("pinned") and float(hold.get("grip", -1.0)) > 0.0:
            return int(idx)
    return None


def execute_screw_on(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    """Screw a cap onto a bottle: `label` the bottle, `cap_label` the cap (picked first unless already held).

    In a two-arm scene one arm holds the bottle (an existing body hold, e.g. left by `unscrew`, is kept; otherwise
    the arm on the far side from the cap, +y, where `unscrew` sets it down) and the other, stiffened, picks the
    cap and turns it on."""
    label, cap = str(args.get("label")), args.get("cap_label")
    two_arm = adapter._arm_slots is not None and label in adapter._tags
    if two_arm:
        from agent.platforms.two_arm_grasp import HOLD_KP, hold_with_reachable_arm

        holder = _holding_arm(adapter)
        if holder is None:
            held, _, turn_arm = hold_with_reachable_arm(adapter, label, work_side_y=1.0)
            if not held.get("ok"):
                return held
        else:
            turn_arm = next(i for i in adapter._arm_slots if i != holder)
        adapter.select_arm(turn_arm)
    picked = _take_cap(adapter, cap)
    if not picked.get("ok"):
        return picked
    # Holding and picking can nudge the bottle: look again so the neck is searched where the bottle now is.
    adapter.observe_world()
    if two_arm:
        adapter.set_driven_stiffness(HOLD_KP)
    try:
        return _screw_on(adapter, args)
    finally:
        if two_arm:
            adapter.set_driven_stiffness(None)


def _take_cap(adapter: LiberoAdapter, cap: Any) -> dict[str, Any]:
    """Pick the cap with the driven arm unless it already holds it."""
    if cap is None or adapter._held_label == str(cap):
        return {"ok": True}
    return adapter.execute_skill("pick", {"label": str(cap)})


def _screw_on(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    he = adapter._held_half_extents
    if he is None:
        return {"ok": False, "fault": {"kind": "CapNotHeld"}}
    ccw, cw = _wrist_travel(adapter)
    robot: dict[str, Any] = {
        "wrist_ccw_travel_rad": ccw,
        "wrist_cw_travel_rad": cw,
        "held_radius_m": float(max(he[0], he[1])),
        "held_height_m": float(2.0 * he[2]),
        "held_bottom_below_grip_m": float(adapter._held_bottom_below_ee if adapter._held_bottom_below_ee is not None else he[2]),
    }
    pitch = adapter._thread_pitch_m.get(str(args.get("label")))
    if pitch:
        robot["thread_pitch_m"] = float(pitch)
    out = _run_contact(adapter, "screw_on", {**args, **robot})
    if out.get("ok"):
        adapter._clear_held_state()
    return out
