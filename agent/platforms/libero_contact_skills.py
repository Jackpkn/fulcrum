"""Non-prehensile and articulated skills (`push`, `press`, `twist`, `pull_articulated`) for `LiberoAdapter`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from agent.platforms.rgbd_geometry import wrap_angle_rad

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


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
        adapter._move_cartesian(pre, target_yaw_rad=yaw, allow_contact_stall=True)
        adapter._move_cartesian(behind, target_yaw_rad=yaw, allow_contact_stall=True)
        adapter._move_cartesian(end, target_yaw_rad=yaw, max_steps=95, allow_contact_stall=True)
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
        adapter._move_cartesian(behind, target_yaw_rad=yaw, allow_contact_stall=True)
        adapter._move_cartesian(end, target_yaw_rad=yaw, max_steps=95, allow_contact_stall=True)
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
    if obj is not None:
        adapter.observe_world()
    adapter._record_current_frame(force=True)
    return {"ok": True, "success": adapter.check_success(), "steps": adapter._total_steps}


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
    adapter._move_cartesian(p + ax * dist, target_yaw_rad=yaw, max_steps=95, allow_contact_stall=True)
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
    return {"ok": True, "success": adapter.check_success(), "steps": adapter._total_steps}
