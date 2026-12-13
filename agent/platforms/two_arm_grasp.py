"""Two-arm bottle hold: one arm side-grasps the bottle body and keeps it fixed while the other unscrews.

The holding arm approaches horizontally (approach along +y toward the bottle, fingers closing across the
bottle's diameter along x) at the bottle's mid-height. Every target comes from the perceived bottle tag, never
from simulator ground truth. Motion uses the same P-control on the driven arm's pose as the idle-arm hold, and
the grasp pose is then registered as that arm's fixed hold target.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from agent.platforms.rgbd_geometry import build_ee_rot, so3_rot_error

PREGRASP_STANDOFF_M = 0.12
# Approach tilt from straight down (90 = horizontal). The Panda's wrist reaches a low, near-horizontal side grasp
# only at this tilt (72 deg converges; 80+ hits the forearm-roll limit). The fingers close along the grip frame's x
# axis (the finger slide joint's world axis at home), which yaw 0 keeps along world x.
GRASP_TILT_DEG = 72.0
IK_ITERS = 400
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


def side_grasp_and_hold(adapter: Any, label: str, arm: int = 0) -> dict[str, Any]:
    """Side-grasp the tagged bottle with `arm` and register that arm's grasp pose as its fixed hold."""
    tag = adapter._tags.get(label)
    if tag is None or tag.get("pos_world") is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget", "label": label}}
    centre = np.asarray(tag["pos_world"], dtype=np.float64)
    radius = float(tag.get("radius_m") or 0.5 * min(tag.get("half_extents", [0.03, 0.03, 0.1])[:2]))
    # The bottle's diameter is perceived, not assumed. The fingers close across x, the approach is +y.
    approach_sign = 1.0 if centre[1] > adapter._ee_pos()[1] else -1.0
    rot = build_ee_rot(0.0, GRASP_TILT_DEG, math.pi / 2.0 * approach_sign)
    adapter.select_arm(arm)
    # Fingertips straddle the bottle's centre line (fingers close across x at mid-height).
    grasp_xyz = np.array([centre[0], centre[1], centre[2]], dtype=np.float64)
    pre_xyz = grasp_xyz - approach_sign * np.array([0.0, PREGRASP_STANDOFF_M, 0.0])
    if not _reach(adapter, pre_xyz, rot, -1.0, MOVE_MAX_STEPS):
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
