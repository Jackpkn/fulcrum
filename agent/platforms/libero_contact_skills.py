"""Non-prehensile and articulated skills (`push`, `press`, `twist`, `pull_articulated`) for `LiberoAdapter`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from agent.platforms.rgbd_geometry import build_ee_rot, frame_points_world, leading_face_offset, wrap_angle_rad

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


STROKE_TOL_M = 0.01  # accept a stroke within 1 cm of the commanded travel
STROKE_MIN_PROGRESS_M = 0.003  # a burst that moves less than this is physically blocked
STROKE_MAX_BURSTS = 5
FACE_MARGIN_M = 0.05  # look this far beyond the contact point for the object face
GRIP_EMPTY_W_M = 0.0018  # same empty-jaw threshold pick uses
TILT_LADDER_DEG = (0.0, 15.0, 30.0, 45.0, 55.0, 65.0)
TRAIL_CLEARANCE_M = 0.005  # hand must trail the fingertip front by this much past an overhead structure
OVERHEAD_MIN_POINTS = 20  # depth points needed to believe a structure is really there


def _guarded_stroke(
    adapter: LiberoAdapter,
    end: np.ndarray,
    axis: np.ndarray,
    yaw: float | None,
    poses: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Drive the EE toward `end` in bursts until reached or physically blocked; measure travel along `axis`.

    `poses` is an escalation ladder of wrist poses: when a burst stops making progress (contact stall),
    the next pose is tried from where the EE stands, so contact itself is the feedback signal."""
    ladder = poses or [{}]
    level = 0
    start = adapter._ee_pos().copy()
    requested = float(np.dot(end - start, axis))
    for _ in range(STROKE_MAX_BURSTS + len(ladder)):
        before = adapter._ee_pos().copy()
        reached, _ = adapter._move_cartesian(
            end, target_yaw_rad=yaw, max_steps=95, allow_contact_stall=True, **ladder[level]
        )
        if reached:
            break
        if float(np.dot(adapter._ee_pos() - before, axis)) < STROKE_MIN_PROGRESS_M:
            if level + 1 >= len(ladder):
                break
            level += 1
    achieved = float(np.dot(adapter._ee_pos() - start, axis))
    return {
        "requested_m": round(requested, 4),
        "achieved_m": round(achieved, 4),
        "remaining_m": round(requested - achieved, 4),
        "complete": requested - achieved <= STROKE_TOL_M,
        "final_pose": ladder[level],
    }


def _tilt_pose(tilt_deg: float, dir_rad: float) -> dict[str, Any]:
    return {} if tilt_deg <= 0.0 else {"target_tilt_deg": tilt_deg, "target_tilt_dir_rad": dir_rad}


def _link_leads(
    adapter: LiberoAdapter, end: np.ndarray, u: np.ndarray, yaw: float, tilt_deg: float
) -> tuple[float, float, float, float]:
    """FK self-model at the stroke end: (fingertip lead, body lead) along `u`, finger reach height below the
    body, and the hand's half-width across the push."""
    dir_rad = math.atan2(float(u[1]), float(u[0]))
    caps, names = adapter._get_fk_guard().capsules_at_pose(end, build_ee_rot(yaw, tilt_deg, dir_rad))
    perp = np.array([-u[1], u[0], 0.0], dtype=np.float64)
    finger_lead = body_lead = -math.inf
    body_low = math.inf
    hand_half_w = 0.0
    for cap, name in zip(caps, names):
        r = float(cap[6])
        for pt in (cap[:3], cap[3:6]):
            lead = float(np.dot(pt - end, u)) + r
            if "finger" in name.lower():
                finger_lead = max(finger_lead, lead)
            else:
                body_lead = max(body_lead, lead)
                body_low = min(body_low, float(pt[2] - end[2]) - r)
                if "hand" in name.lower():
                    hand_half_w = max(hand_half_w, abs(float(np.dot(pt - end, perp))) + r)
    return finger_lead, body_lead, body_low, hand_half_w


def _push_pose_ladder(
    adapter: LiberoAdapter, start: np.ndarray, end: np.ndarray, u: np.ndarray, yaw: float
) -> list[dict[str, Any]]:
    """Wrist poses for a push, least tilted first. Tilt is only needed when a structure above the fingers'
    reach lies ahead of the contact: then the hand must trail the fingertips so the tool leads."""
    if abs(float(u[2])) > 0.45:
        return [{}]
    dir_rad = math.atan2(float(u[1]), float(u[0]))
    requested = float(np.dot(end - start, u))
    _, _, reach_h, half_w = _link_leads(adapter, end, u, yaw, 0.0)
    pts = frame_points_world(adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size))
    rel = pts - start
    t = rel @ u
    lateral = np.abs(rel @ np.array([-u[1], u[0], 0.0], dtype=np.float64))
    dz = rel[:, 2]
    overhead = (t > 0.0) & (t <= requested + FACE_MARGIN_M) & (lateral <= half_w) & (dz >= reach_h)
    if int(overhead.sum()) < OVERHEAD_MIN_POINTS:
        return [{}]
    t_obs = float(np.percentile(t[overhead], 2.0))
    # Hand front at the end = face travel - trail; it must stay behind the overhead structure.
    need_trail = min(requested - t_obs, 0.0) + TRAIL_CLEARANCE_M
    ladder: list[dict[str, Any]] = []
    for tilt in TILT_LADDER_DEG:
        finger_lead, body_lead, _, _ = _link_leads(adapter, end, u, yaw, tilt)
        if ladder or finger_lead - body_lead >= need_trail:
            ladder.append(_tilt_pose(tilt, dir_rad))
    return ladder or [_tilt_pose(TILT_LADDER_DEG[-1], dir_rad)]


def _observe_face(adapter: LiberoAdapter, anchor: np.ndarray, march_dir: np.ndarray, lead_in_m: float, reach_m: float) -> float | None:
    frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    return leading_face_offset(frame, anchor, march_dir, lead_in_m=lead_in_m, reach_m=reach_m)


def _object_verdict(
    adapter: LiberoAdapter, stroke: dict[str, Any], requested_m: float, moved_m: float | None
) -> dict[str, Any]:
    """Judge a contact skill by how far the object's observed face moved, not by how far the EE travelled."""
    res: dict[str, Any] = {"stroke": stroke, "object_requested_m": round(requested_m, 4)}
    if moved_m is None:
        res["ok"] = False
        res["fault"] = {"kind": "ObjectNotObserved"}
    else:
        res["object_moved_m"] = round(moved_m, 4)
        res["ok"] = moved_m >= requested_m - STROKE_TOL_M
        if not res["ok"]:
            res["fault"] = {"kind": "ObjectShortOfTarget", "remaining_m": round(requested_m - moved_m, 4)}
    res["success"] = adapter.check_success()
    res["steps"] = adapter._total_steps
    return res


def execute_push(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    resolved = adapter._resolve_point(args, "label")
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    t = np.asarray(args["target_xyz"], dtype=np.float64)
    u = adapter._unit_vec(t - p, 3)
    if u is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    behind_m = float(args.get("behind_m", 0.06 if obj is not None else 0.04))
    z_lift = float(args.get("approach_lift_m", 0.14))
    behind = p - u * behind_m
    behind[2] = max(adapter._table_z + 0.015, behind[2])
    end = t.copy()
    end[2] = max(adapter._table_z + 0.015, end[2])
    yaw = adapter._resolve_yaw(args.get("yaw_rad"), obj)
    req_push_lbl = str(args["label"]) if args.get("label") is not None else None
    requested_m = float(np.dot(t - p, u))
    face_reach_m = requested_m + FACE_MARGIN_M
    face_before = _observe_face(adapter, p, u, FACE_MARGIN_M, face_reach_m)
    use_yaw = yaw if yaw is not None else adapter._ee_yaw()
    if args.get("tilt_deg") is not None:
        dir_rad = float(args.get("tilt_dir_rad", math.atan2(float(u[1]), float(u[0]))))
        poses = [_tilt_pose(float(args["tilt_deg"]), dir_rad)]
    else:
        poses = _push_pose_ladder(adapter, p, end, u, use_yaw)
    tilt = poses[0]
    adapter._set_audit_context(active_target=req_push_lbl, phase="approach")
    adapter._set_gripper(bool(args.get("gripper_closed", True)), 8)

    horiz_dir: np.ndarray | None = None
    if args.get("approach_dir") is not None:
        horiz_dir = adapter._unit_vec(args["approach_dir"], 3)
        if horiz_dir is None:
            return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    elif abs(float(u[2])) < 0.45:
        has_overhang = any(
            math.hypot(float(cl["centroid"][0]) - float(behind[0]), float(cl["centroid"][1]) - float(behind[1]))
            < max(0.12, max(float(cl["half_extents"][0]), float(cl["half_extents"][1])) + 0.03)
            and (float(cl["centroid"][2]) + float(cl["half_extents"][2])) > float(behind[2]) + 0.05
            for cl in adapter._last_clusters
        )
        if has_overhang:
            horiz_dir = adapter._unit_vec(np.array([u[0], u[1], 0.0], dtype=np.float64), 3)

    if horiz_dir is not None:
        pre = behind - horiz_dir * 0.12
        pre[2] = max(adapter._table_z + 0.015, pre[2])
        reached, stalled = adapter._move_cartesian(
            np.array([pre[0], pre[1], max(pre[2] + z_lift, adapter._table_z + 0.24)]),
            target_yaw_rad=yaw,
        )
        if not reached:
            return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
        adapter._set_audit_context(active_target=req_push_lbl, phase="scoop_slide")
        adapter._move_cartesian(pre, target_yaw_rad=yaw, allow_contact_stall=True, **tilt)
        adapter._move_cartesian(behind, target_yaw_rad=yaw, allow_contact_stall=True, **tilt)
        stroke = _guarded_stroke(adapter, end, u, yaw, poses)
        adapter._move_cartesian(pre, target_yaw_rad=None, max_steps=65, allow_contact_stall=True, min_steps_before_stall=35)
        adapter._move_cartesian(
            np.array([pre[0], pre[1], max(pre[2] + z_lift, adapter._table_z + 0.24)]),
            target_yaw_rad=None,
            allow_contact_stall=True,
            min_steps_before_stall=35,
        )
    else:
        reached, stalled = adapter._move_cartesian(
            np.array([behind[0], behind[1], behind[2] + z_lift]), target_yaw_rad=yaw
        )
        if not reached:
            return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
        adapter._set_audit_context(active_target=req_push_lbl, phase="scoop_slide")
        adapter._move_cartesian(behind, target_yaw_rad=yaw, allow_contact_stall=True, **tilt)
        stroke = _guarded_stroke(adapter, end, u, yaw, poses)
        adapter._move_cartesian(
            np.array([end[0], end[1], end[2] + z_lift]),
            target_yaw_rad=None,
            allow_contact_stall=True,
            min_steps_before_stall=35,
        )
    adapter._set_audit_context(active_target=None, phase="idle")
    adapter._move_cartesian(
        adapter._home_ee,
        target_yaw_rad=adapter._home_yaw,
        target_tilt_deg=0.0,
        max_steps=95,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    face_after = _observe_face(adapter, p, u, FACE_MARGIN_M, face_reach_m)
    if obj is not None:
        adapter.observe_world()
    adapter._record_current_frame(force=True)
    moved = None if face_before is None or face_after is None else face_after - face_before
    return _object_verdict(adapter, stroke, requested_m, moved)


def execute_press(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    resolved = adapter._resolve_point(args, "label")
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, _ = resolved
    ax = adapter._unit_vec(args.get("axis", [0.0, 0.0, -1.0]), 3)
    if ax is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    depth_m = float(args.get("depth_m", 0.02))
    adapter._set_gripper(True, 8)
    reached, stalled = adapter._move_cartesian(p - ax * 0.12)
    if not reached:
        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
    adapter._move_cartesian(p + ax * depth_m, allow_contact_stall=True)
    adapter._move_cartesian(p - ax * 0.14, target_yaw_rad=None, allow_contact_stall=True, min_steps_before_stall=35)
    adapter._move_cartesian(
        adapter._home_ee,
        target_yaw_rad=adapter._home_yaw,
        max_steps=95,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._record_current_frame(force=True)
    return {"ok": True, "success": adapter.check_success(), "steps": adapter._total_steps}


def execute_twist(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    resolved = adapter._resolve_point(args, "label")
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    angle_rad = float(args.get("angle_rad", 1.57))
    start_yaw = adapter._resolve_yaw(args.get("yaw_rad"), obj)
    if start_yaw is None:
        start_yaw = adapter._ee_yaw()
    adapter._set_gripper(False, 8)
    reached, stalled = adapter._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]), target_yaw_rad=start_yaw)
    if not reached:
        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
    adapter._move_cartesian(p, target_yaw_rad=start_yaw, allow_contact_stall=True)
    adapter._set_gripper(True, 16)
    n_seg = max(2, int(math.ceil(abs(angle_rad) / 0.6)))
    for k in range(1, n_seg + 1):
        seg_yaw = wrap_angle_rad(start_yaw + angle_rad * (k / n_seg))
        adapter._move_cartesian(p, target_yaw_rad=seg_yaw, max_steps=35, allow_contact_stall=True)
    adapter._set_gripper(False, 10)
    adapter._move_cartesian(
        np.array([p[0], p[1], p[2] + 0.16]),
        target_yaw_rad=None,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._move_cartesian(
        adapter._home_ee,
        target_yaw_rad=adapter._home_yaw,
        max_steps=95,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._record_current_frame(force=True)
    return {"ok": True, "success": adapter.check_success(), "steps": adapter._total_steps}


def execute_pull_articulated(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    resolved = adapter._resolve_point(args, "handle_label")
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    if args.get("pull_axis_hint") is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    ax = adapter._unit_vec(args["pull_axis_hint"], 3)
    if ax is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    dist = float(args.get("distance_m", 0.14))
    pull_lead_in = dist + FACE_MARGIN_M
    face_before = _observe_face(adapter, p, -ax, pull_lead_in, FACE_MARGIN_M)
    yaw = adapter._resolve_yaw(args.get("yaw_rad"), obj)
    adapter._set_gripper(False, 8)
    if args.get("approach_dir") is not None:
        ad = adapter._unit_vec(args["approach_dir"], 3)
        if ad is None:
            return {"ok": False, "fault": {"kind": "InvalidTarget"}}
        pre = p - ad * 0.12
        reached, stalled = adapter._move_cartesian(
            np.array([pre[0], pre[1], max(pre[2] + 0.12, adapter._table_z + 0.24)]), target_yaw_rad=yaw
        )
        if not reached:
            return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
        adapter._move_cartesian(pre, target_yaw_rad=yaw, allow_contact_stall=True)
    else:
        reached, stalled = adapter._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]), target_yaw_rad=yaw)
        if not reached:
            return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
    adapter._move_cartesian(p, target_yaw_rad=yaw, allow_contact_stall=True)
    adapter._set_gripper(True, 18)
    jaw_closed_w = adapter._jaw_width_m()
    stroke = _guarded_stroke(adapter, adapter._ee_pos() + ax * dist, ax, yaw)
    # Fingers closing fully means the handle was never between them (or slipped out).
    grip_held = jaw_closed_w > GRIP_EMPTY_W_M and adapter._jaw_width_m() > GRIP_EMPTY_W_M
    adapter._set_gripper(False, 12)
    adapter._move_cartesian(
        adapter._ee_pos() + np.array([0.0, 0.0, 0.14]),
        target_yaw_rad=None,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._move_cartesian(
        adapter._home_ee,
        target_yaw_rad=adapter._home_yaw,
        max_steps=95,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._record_current_frame(force=True)
    if not grip_held:
        return {
            "ok": False,
            "fault": {"kind": "GripperEmpty", "jaw_width_m": round(jaw_closed_w, 4)},
            "stroke": stroke,
            "success": adapter.check_success(),
            "steps": adapter._total_steps,
        }
    face_after = _observe_face(adapter, p, -ax, pull_lead_in, FACE_MARGIN_M)
    moved = None if face_before is None or face_after is None else face_before - face_after
    return _object_verdict(adapter, stroke, dist, moved)
