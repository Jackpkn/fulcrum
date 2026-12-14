"""Two-arm bottle hold: one arm side-grasps the bottle body and keeps it fixed while the other unscrews.

The arm whose base is nearer the bottle holds it, unless it cannot reach the grasp (too close to fold into it),
in which case the other arm holds; the remaining arm turns the cap from above. The holding arm approaches nearly horizontally along the line from its own base to the bottle,
fingers closing across the bottle's diameter perpendicular to that line, at mid-body, below the turning hand. Every target comes from the perceived bottle
tag and the robot's own base pose, never from simulator ground truth of the object. Motion uses the same
P-control on the driven arm's pose as the idle-arm hold, and the grasp pose is then registered as that arm's
fixed hold target.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from agent.platforms.rgbd_geometry import BODY_SPAN_FRAC, build_ee_rot, so3_rot_error

PREGRASP_STANDOFF_M = 0.12
# Grasp height on the perceived body, as a share of its height from the bottom. Lower would shorten the hold's
# lever, but at the approach tilt below the Panda reaches a third of the way up on 1 of 5 placements (probe).
GRASP_HEIGHT_FRAC = 0.5
# Approach tilt from straight down (90 = horizontal). The Panda's wrist reaches a low, near-horizontal side grasp
# only at this tilt (72 deg converges; 80+ hits the forearm-roll limit). The fingers close along the grip frame's x
# axis (the finger slide joint's world axis at home), which yaw 0 keeps along world x.
GRASP_TILT_DEG = 72.0
IK_ITERS = 400
# Converts an orientation miss (rad) into an equivalent position miss: the hand's length.
IK_LEVER_M = 0.1
# Task-space stiffness of the holding arm while idle (the base OSC gain is far too soft to resist the thread).
HOLD_KP = 600.0
CLOSE_STEPS = 30
MOVE_TOL_M = 0.004
MOVE_TOL_RAD = 0.05
MOVE_MAX_STEPS = 400
GAIN_PER_M = 10.5
MAX_DPOS = 0.92
MIN_HELD_JAW_M = 0.012


def _reach(adapter: Any, pos: np.ndarray, rot: np.ndarray, grip: float, max_steps: int) -> bool:
    """Move the driven arm to `(pos, rot)`, with the null-space posture seeded from the IK solution.

    Without the seed the controller's home posture drives the forearm into its joint limit at this low reach.
    """
    guard = adapter._get_fk_guard()
    q_now, _ = guard._live_q()
    q_ik = np.asarray(guard.mirror.ik(q_now, pos, rot, IK_ITERS), dtype=np.float64)
    controller = adapter._robot().controller
    nominal = np.array(controller.initial_joint, dtype=np.float64)
    controller.initial_joint = q_ik
    try:
        return _move_to(adapter, pos, rot, grip, max_steps)
    finally:
        controller.initial_joint = nominal


def _ik_miss(adapter: Any, points: tuple[np.ndarray, ...], rot: np.ndarray) -> float:
    """Worst IK miss over `points` at orientation `rot`: position error (m) plus a lever-scaled rotation error."""
    guard = adapter._get_fk_guard()
    q, _ = guard._live_q()
    worst = 0.0
    for pos in points:
        q = np.asarray(guard.mirror.ik(q, pos, rot, IK_ITERS), dtype=np.float64)
        _, p_fk, r_fk = guard.mirror.capsules(q, None)
        miss = float(np.linalg.norm(np.asarray(p_fk) - pos)) + IK_LEVER_M * float(np.linalg.norm(so3_rot_error(rot, np.asarray(r_fk))))
        worst = max(worst, miss)
    return worst


def _servo_step(adapter: Any, pos: np.ndarray, rot: np.ndarray, grip: float) -> bool:
    """One P-control step of the driven arm toward the fixed target `(pos, rot)`. False if the episode ended."""
    cur = adapter._ee_pos()
    rot_err = so3_rot_error(rot, adapter._ee_rot())
    raw = (pos - cur) * GAIN_PER_M
    n = float(np.linalg.norm(raw))
    dpos = raw * (MAX_DPOS / n) if n > MAX_DPOS else raw
    drot = np.clip(rot_err * 2.6, -0.72, 0.72)
    return bool(adapter._step_env(np.array([*dpos, *drot, grip], dtype=np.float64)))


def _move_to(adapter: Any, pos: np.ndarray, rot: np.ndarray, grip: float, max_steps: int) -> bool:
    """Servo the driven arm to `(pos, rot)` with gripper command `grip`. True once within tolerance."""
    for _ in range(max_steps):
        if float(np.linalg.norm(pos - adapter._ee_pos())) < MOVE_TOL_M and float(
            np.linalg.norm(so3_rot_error(rot, adapter._ee_rot()))
        ) < MOVE_TOL_RAD:
            return True
        if not _servo_step(adapter, pos, rot, grip):
            return False
    return False


def arm_base_xy(adapter: Any, idx: int) -> np.ndarray:
    """Horizontal position of arm `idx`'s base (the robot's own model, not a perceived object)."""
    sim = adapter._env.env.sim
    return np.asarray(sim.data.body_xpos[sim.model.body_name2id(f"robot{idx}_base")][:2], dtype=np.float64)


def _hold_plan(
    adapter: Any, label: str, arm: int, raise_m: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """`(pre_xyz, grasp_xyz, rot, ik_miss)` of `arm`'s side grasp on the tagged object (selects `arm`), `raise_m`
    above the `GRASP_HEIGHT_FRAC` height."""
    tag = adapter._tags[label]
    centre = np.asarray(tag["pos_world"], dtype=np.float64)
    half_z = float(tag.get("half_extents", [0.0, 0.0, 0.0])[2])
    adapter.select_arm(arm)
    # Approach along the line from this arm's base to the bottle; the fingers close across that line.
    to_bottle = centre[:2] - arm_base_xy(adapter, arm)
    heading = math.atan2(float(to_bottle[1]), float(to_bottle[0]))
    bottom_z = float(centre[2]) - half_z
    grasp_xyz = np.array([centre[0], centre[1], bottom_z + GRASP_HEIGHT_FRAC * 2.0 * half_z + raise_m], dtype=np.float64)
    pre_xyz = grasp_xyz - PREGRASP_STANDOFF_M * np.array([math.cos(heading), math.sin(heading), 0.0])
    # Either finger order closes across the line; keep the one the arm's kinematics actually reaches.
    scored = [
        (_ik_miss(adapter, (pre_xyz, grasp_xyz), r), r)
        for r in (build_ee_rot(heading + side * math.pi / 2.0, GRASP_TILT_DEG, heading) for side in (-1.0, 1.0))
    ]
    miss, rot = min(scored, key=lambda t: t[0])
    return pre_xyz, grasp_xyz, rot, miss


def hold_with_reachable_arm(
    adapter: Any, label: str, work_side_y: float | None = None
) -> tuple[dict[str, Any], int, int]:
    """Side-grasp the tagged object with whichever arm reaches it; returns `(result, holding arm, turning arm)`.

    With `work_side_y` (+1 or -1: the side the other hand sets things down on, e.g. the cap), the arm based on
    the far side holds first, so the working arm never reaches over the held object (its forearm would knock
    it over). Otherwise the nearer arm tries first. If it cannot reach its pre-grasp (still a standoff away
    from the object, nothing touched), it is sent back to its start pose and the other arm holds instead.
    """
    centre = np.asarray(adapter._tags[label]["pos_world"][:2], dtype=np.float64)

    def order(i: int) -> tuple[float, float]:
        base = arm_base_xy(adapter, i)
        side = float(work_side_y) * float(base[1]) if work_side_y is not None else 0.0
        return side, float(np.linalg.norm(centre - base))

    arms = sorted(adapter._arm_slots, key=order)
    home = {i: (adapter._arm_site_pose(i, int(adapter._arm_slots[i]["grip_site_id"]))) for i in arms}
    result: dict[str, Any] = {"ok": False, "fault": {"kind": "InvalidTarget", "label": label}}
    for k, arm in enumerate(arms):
        result = side_grasp_and_hold(adapter, label, arm=arm)
        if result.get("ok") or (result.get("fault") or {}).get("kind") != "PreGraspUnreachable":
            return result, arm, arms[(k + 1) % len(arms)]
        adapter.set_hold(arm, home[arm][0], home[arm][1], -1.0, pin=True)
    return result, arms[0], arms[-1]


def side_grasp_and_hold(adapter: Any, label: str, arm: int = 0) -> dict[str, Any]:
    """Side-grasp the tagged bottle with `arm` and register that arm's grasp pose as its fixed hold."""
    tag = adapter._tags.get(label)
    if tag is None or tag.get("pos_world") is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget", "label": label}}
    # Low reaches can stop short (the forearm meets the arm's own pedestal, which the IK does not see). The hand
    # then stands short of the pre-grasp by a measured distance: raise the grasp by that much and try again, up
    # to the shoulder (a shorter, capless bottle puts the mid-body grasp there).
    half_z = float(tag.get("half_extents", [0.0, 0.0, 0.0])[2])
    max_raise = (BODY_SPAN_FRAC - GRASP_HEIGHT_FRAC) * 2.0 * half_z
    raise_m = 0.0
    while True:
        pre_xyz, grasp_xyz, rot, _ = _hold_plan(adapter, label, arm, raise_m)
        if _reach(adapter, pre_xyz, rot, -1.0, MOVE_MAX_STEPS):
            break
        raise_m += float(np.linalg.norm(pre_xyz - adapter._ee_pos()))
        if raise_m > max_raise:
            return {"ok": False, "fault": {"kind": "PreGraspUnreachable", "arm": arm}}
    if not _reach(adapter, grasp_xyz, rot, -1.0, MOVE_MAX_STEPS):
        return {"ok": False, "fault": {"kind": "GraspUnreachable", "arm": arm}}
    # Close while servoing to the fixed grasp pose, so the squeeze reaction does not drag the hand.
    for _ in range(CLOSE_STEPS):
        if not _servo_step(adapter, grasp_xyz, rot, 1.0):
            break
    jaw = adapter._jaw_width_m()
    if jaw < MIN_HELD_JAW_M:
        return {"ok": False, "fault": {"kind": "CapMissed", "arm": arm, "jaw_width_m": round(jaw, 4)}}
    adapter._gripper_cmd = 1.0
    # The hold target is where the squeeze settled: the bottle slides with the hand, so the commanded pose
    # is not the held one. Friction with the table is what the hold must resist from here on.
    settled_pos, settled_rot = adapter._arm_site_pose(arm, adapter._grip_site_id)
    adapter.set_hold(arm, settled_pos, settled_rot, 1.0, pin=True, kp=HOLD_KP)
    return {
        "ok": True,
        "arm": arm,
        "grasp_xyz": [round(float(v), 4) for v in settled_pos],
        "commanded_xyz": [round(float(v), 4) for v in grasp_xyz],
        "jaw_width_m": round(jaw, 4),
    }
