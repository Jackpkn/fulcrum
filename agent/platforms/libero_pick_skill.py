"""Verified `tag_object` and `pick` skills (including oblique `SO(3)` plate scoop) for `LiberoAdapter`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from agent.platforms.affordance_grasps import (
    is_rolling_spheroid,
    rank_plate_scoop_candidates,
    select_curved_spine_grasp,
)
from agent.platforms.arm_collision import extract_mujoco_arm_capsules
from agent.platforms.planner_bridge import diagnose_nearest_blocker, find_clear_parking_xyz
from agent.platforms.rgbd_geometry import build_ee_rot, wrap_angle_rad
from agent.platforms.tag_tracker import build_tag_entry
from agent.platforms.trajectory_profiler import estimate_payload_mass_kg
from agent.platforms.wrist_servo import compute_wrist_servo_xy_correction

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


def execute_tag_object(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    label = str(args.get("label", "")).strip()
    if not label:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    cl: dict[str, Any] | None = None
    if args.get("box_uv") is not None:
        box = [int(round(float(v))) for v in args["box_uv"]]
        frame = adapter._last_ov_frame or adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
        h, w = frame.depth_m.shape[:2]
        if len(box) != 4:
            return {"ok": False, "fault": {"kind": "InvalidTarget"}}
        u0, v0 = max(0, min(w - 1, box[0])), max(0, min(h - 1, box[1]))
        u1, v1 = max(0, min(w, box[2])), max(0, min(h, box[3]))
        if u1 <= u0 + 2 or v1 <= v0 + 2:
            return {"ok": False, "fault": {"kind": "InvalidTarget"}}
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[v0:v1, u0:u1] = 1
        _, sub_clusters = adapter._rgbd.extract_clusters(
            frame, adapter.profile, mask_u8=mask, stride_px=1, voxel_size_m=0.007
        )
        if not sub_clusters:
            return {"ok": False, "fault": {"kind": "InvalidTarget"}}
        cl = max(sub_clusters, key=lambda item: int(item["point_count"]))
    elif args.get("cluster_id") is not None:
        cid = int(args["cluster_id"])
        cl = next((c for c in adapter._last_clusters if c["cluster_id"] == cid), None)
    if cl is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}

    tag_entry = build_tag_entry(
        cl,
        is_container=bool(args.get("is_container", False)),
        region_anchor=(args.get("box_uv") is not None),
    )
    adapter._tags[label] = tag_entry
    adapter._episodic.update(
        {
            "total_steps": adapter._total_steps,
            "objects": [{"label": label, **tag_entry, "visibility": "Visible"}],
            "containment": [],
        },
        visible_labels={label},
    )
    return {
        "ok": True,
        "tagged": label,
        "pos_world": cl["centroid"],
        "mean_rgb": cl.get("mean_rgb"),
        "is_hollow_open": tag_entry["is_hollow_open"],
    }


def _execute_plate_scoop_pick(
    adapter: LiberoAdapter,
    args: dict[str, Any],
    *,
    req_lbl: str | None,
    p: np.ndarray,
    he: list[float],
    obj: dict[str, Any] | None,
    retry_idx: int,
    max_pick_retries: int,
) -> dict[str, Any]:
    adapter._last_ov_frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    candidates = rank_plate_scoop_candidates(
        p,
        he,
        adapter._table_z,
        obj.get("plate_lip") if obj is not None else None,
        adapter._last_clusters,
        adapter.profile.arm_base_xyz,
        adapter._home_yaw,
        preferred_out_xy=args.get("scoop_out_xy"),
    )
    excl = [req_lbl] if req_lbl is not None else []
    try_all = bool(args.get("auto_select_clear_azimuth", True)) and (args.get("scoop_out_xy") is None)
    eval_pool = candidates if try_all else candidates[:1]
    chosen_scoop = None
    last_fk: dict[str, Any] | None = None
    fk_guard = adapter._get_fk_guard()

    for cand in eval_pool:
        cand_hz = max(float(cand.lift_xyz[2]), adapter._table_z + 0.24)
        cand_stage = np.array(
            [cand.pre_scoop_xyz[0], cand.pre_scoop_xyz[1], max(float(cand.pre_scoop_xyz[2]) + 0.08, adapter._table_z + 0.12)],
            dtype=np.float64,
        )
        r_flat = build_ee_rot(cand.yaw_rad, 0.0, 0.0)
        r_scoop = build_ee_rot(cand.yaw_rad, cand.tilt_deg, cand.tilt_dir_rad)
        fk_res = fk_guard.check_so3_trajectory(
            adapter._rgbd,
            adapter._last_ov_frame,
            adapter.profile,
            table_z=adapter._table_z,
            waypoints_pos=[
                np.array([cand.pre_scoop_xyz[0], cand.pre_scoop_xyz[1], cand_hz], dtype=np.float64),
                cand_stage,
                cand.pre_scoop_xyz,
                cand.grasp_xyz,
            ],
            waypoints_rot=[r_flat, r_scoop, r_scoop, r_scoop],
            rot_start=r_flat,
            rot_end=r_scoop,
            tags=adapter._tags,
            clusters=adapter._last_clusters,
            exclude_labels=excl,
            n_samples=9,
            min_clearance_m=0.014,
        )
        last_fk = fk_res
        if not fk_res.get("ok"):
            continue
        place_tgt = args.get("_place_target_xyz")
        if place_tgt is not None:
            pt = np.asarray(place_tgt, dtype=np.float64)
            dst_ee_xy = pt[:2] + cand.rim_offset_xy
            dst_hz = max(float(pt[2]) + 0.14, adapter._table_z + 0.19)
            dst_tz = max(adapter._table_z + 0.038, float(pt[2]))
            dst_excl = [*excl, *[str(x) for x in args.get("_place_exclude_labels", [])]]
            fk_dst = fk_guard.check_so3_trajectory(
                adapter._rgbd,
                adapter._last_ov_frame,
                adapter.profile,
                table_z=adapter._table_z,
                waypoints_pos=[
                    np.array([dst_ee_xy[0], dst_ee_xy[1], dst_hz], dtype=np.float64),
                    np.array([dst_ee_xy[0], dst_ee_xy[1], dst_tz], dtype=np.float64),
                ],
                waypoints_rot=[r_scoop, r_scoop],
                rot_start=r_scoop,
                rot_end=r_scoop,
                tags=adapter._tags,
                clusters=adapter._last_clusters,
                exclude_labels=dst_excl,
                n_samples=6,
                min_clearance_m=0.010,
            )
            last_fk = fk_dst
            if not fk_dst.get("ok"):
                continue
        chosen_scoop = cand
        break

    if chosen_scoop is None:
        fk_err = last_fk or {
            "colliding_link": "gripper0_hand_collision",
            "obstacle_id": "unknown",
            "collision_z_m": round(adapter._table_z + 0.10, 3),
            "clearance_m": -0.01,
            "message": "REFUSED: wrist scoop overhang blocked",
        }
        return {
            "ok": False,
            "fault": {
                "kind": "WristSweptCollision",
                "colliding_link": fk_err["colliding_link"],
                "obstacle_id": fk_err["obstacle_id"],
                "collision_z_m": fk_err["collision_z_m"],
                "clearance_m": fk_err["clearance_m"],
                "message": fk_err["message"],
            },
            "grasp_mode": "plate_scoop",
            "steps": adapter._total_steps,
        }

    scoop = chosen_scoop
    adapter._set_audit_context(active_target=req_lbl, phase="approach")
    adapter._set_gripper(False, 8)
    hover_z = max(float(scoop.lift_xyz[2]), adapter._table_z + 0.24)
    waypoints, min_d, worst_link = adapter._plan_transit_waypoints(
        (float(scoop.pre_scoop_xyz[0]), float(scoop.pre_scoop_xyz[1])),
        hover_z,
        exclude_labels=excl,
    )
    if waypoints is None:
        return {
            "ok": False,
            "fault": {"kind": "SweptCollision", "link": worst_link, "clearance_m": round(min_d, 4)},
        }
    cur_ee = adapter._ee_pos()
    if float(cur_ee[2]) < hover_z - 0.04:
        waypoints = [np.array([cur_ee[0], cur_ee[1], hover_z], dtype=np.float64), *waypoints]
    reached, stalled = adapter._move_blended_waypoints(
        waypoints,
        target_yaw_rad=scoop.yaw_rad,
        target_tilt_deg=0.0,
        exclude_labels=excl,
    )
    if not reached:
        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}

    tilt_staging = np.array(
        [scoop.pre_scoop_xyz[0], scoop.pre_scoop_xyz[1], max(float(scoop.pre_scoop_xyz[2]) + 0.08, adapter._table_z + 0.12)],
        dtype=np.float64,
    )
    adapter._move_cartesian(
        tilt_staging,
        target_yaw_rad=scoop.yaw_rad,
        target_tilt_deg=scoop.tilt_deg,
        target_tilt_dir_rad=scoop.tilt_dir_rad,
        tol_m=0.014,
        allow_contact_stall=True,
        min_steps_before_stall=45,
    )
    adapter._set_audit_context(active_target=req_lbl, phase="scoop_slide")
    adapter._move_cartesian(
        scoop.pre_scoop_xyz,
        target_yaw_rad=scoop.yaw_rad,
        target_tilt_deg=scoop.tilt_deg,
        target_tilt_dir_rad=scoop.tilt_dir_rad,
        max_steps=110,
        tol_m=0.004,
        allow_contact_stall=True,
        min_steps_before_stall=120,
        max_step_speed=0.45,
    )
    adapter._move_cartesian(
        scoop.grasp_xyz,
        target_yaw_rad=scoop.yaw_rad,
        target_tilt_deg=scoop.tilt_deg,
        target_tilt_dir_rad=scoop.tilt_dir_rad,
        max_steps=135,
        tol_m=0.003,
        allow_contact_stall=True,
        min_steps_before_stall=140,
        max_step_speed=0.42,
    )
    adapter._set_audit_context(active_target=req_lbl, phase="grasp_close")
    adapter._set_gripper(True, 26)
    outward_xy = -np.array([math.cos(scoop.tilt_dir_rad), math.sin(scoop.tilt_dir_rad)], dtype=np.float64)
    adapter._held_plate_scoop = (scoop.yaw_rad, scoop.tilt_deg, scoop.tilt_dir_rad, outward_xy)
    adapter._held_payload_mass_kg = estimate_payload_mass_kg(he, is_thin_plate=True)
    adapter._held_half_extents = list(he)
    adapter._set_audit_context(active_target=req_lbl, phase="carry")
    adapter._move_cartesian(
        scoop.lift_xyz,
        target_yaw_rad=scoop.yaw_rad,
        target_tilt_deg=scoop.tilt_deg,
        target_tilt_dir_rad=scoop.tilt_dir_rad,
        max_steps=95,
        tol_m=0.025,
        allow_contact_stall=True,
        min_steps_before_stall=60,
        max_step_speed=0.38,
    )
    jaw_w = adapter._jaw_width_m()
    if jaw_w <= 0.0018:
        adapter._clear_held_state()
        adapter._set_gripper(False, 8)
        adapter._move_cartesian(
            np.array([scoop.pre_scoop_xyz[0], scoop.pre_scoop_xyz[1], hover_z], dtype=np.float64),
            target_yaw_rad=adapter._home_yaw,
            target_tilt_deg=0.0,
            allow_contact_stall=True,
        )
        if retry_idx < max_pick_retries:
            adapter.observe_world()
            return adapter.execute_skill(
                "pick",
                {**args, "auto_select_clear_azimuth": True, "_pick_retry": retry_idx + 1},
            )
        adapter._move_cartesian(
            adapter._home_ee, target_yaw_rad=adapter._home_yaw, target_tilt_deg=0.0, allow_contact_stall=True
        )
        return {
            "ok": False,
            "fault": {"kind": "GripperEmpty", "jaw_width_m": round(jaw_w, 4), "retries": retry_idx},
            "grasp_mode": "plate_scoop",
            "steps": adapter._total_steps,
        }

    adapter._held_rim_offset_xy = scoop.rim_offset_xy.copy()
    adapter._held_label = req_lbl
    adapter._held_initial_jaw_w = jaw_w
    if req_lbl is not None:
        orig_p = obj["pos_world"] if obj is not None else [float(p[0]), float(p[1]), float(p[2])]
        adapter._episodic.note_pickup(req_lbl, orig_p, adapter._total_steps)
    adapter._record_current_frame(force=True)
    return {
        "ok": True,
        "grasp_mode": "plate_scoop",
        "jaw_width_m": round(jaw_w, 4),
        "recovery_attempts": retry_idx,
        "steps": adapter._total_steps,
    }


def execute_pick(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    req_lbl = str(args["label"]) if args.get("label") is not None else None
    if req_lbl is not None and req_lbl in adapter._tags and adapter._tags[req_lbl].get("visibility") == "Occluded":
        perm = adapter._episodic.resolve_permanence_position(req_lbl, adapter._tags)
        if perm is not None:
            return {
                "ok": False,
                "fault": {
                    "kind": "BlockedByClosedContainer",
                    "container": perm["container"],
                    "anchor_xyz": perm["anchor_xyz"],
                },
            }
    resolved = adapter._resolve_point(args, "label")
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    if obj is not None:
        he = [float(v) for v in obj["half_extents"]]
    elif args.get("half_extents") is not None:
        he = [float(v) for v in args["half_extents"][:3]]
    else:
        he = [0.0, 0.0, max(0.005, float(p[2] - adapter._table_z))]

    hz = float(he[2])
    min_w = 2.0 * min(float(he[0]), float(he[1]))
    gmode = str(args.get("grasp_mode", "")).lower()
    rim_req = gmode == "rim"
    handle_req = gmode == "handle"
    plate_scoop_req = gmode in ("plate_scoop", "scoop") or (
        not rim_req
        and not handle_req
        and obj is not None
        and args.get("start_xyz") is None
        and bool(obj.get("is_thin_plate", False))
        and min_w > adapter.profile.gripper_max_width_m
    )
    use_rim = not plate_scoop_req and (
        rim_req
        or (
            not handle_req
            and obj is not None
            and args.get("start_xyz") is None
            and (bool(obj.get("is_container", False)) or bool(obj.get("is_hollow_open", False)))
            and min_w > adapter.profile.gripper_max_width_m
        )
    )

    adapter._clear_held_state()
    adapter._held_rolling = len(he) >= 3 and min(he[0], he[1]) > 0.015 and is_rolling_spheroid(he)
    yaw = adapter._resolve_yaw(args.get("yaw_rad"), obj)
    retry_idx = int(args.get("_pick_retry", 0))
    max_pick_retries = int(args.get("max_retries", 2))

    if plate_scoop_req:
        return _execute_plate_scoop_pick(
            adapter,
            args,
            req_lbl=req_lbl,
            p=p,
            he=he,
            obj=obj,
            retry_idx=retry_idx,
            max_pick_retries=max_pick_retries,
        )

    ridge_used = False
    spine_used = False
    if handle_req and obj is not None and obj.get("handle_grasp"):
        hg = obj["handle_grasp"]
        h_xyz = np.asarray(hg["xyz"], dtype=np.float64)
        adapter._held_rim_offset_xy = (h_xyz[:2] - p[:2]).copy()
        p = h_xyz
        if yaw is None:
            yaw = float(hg["yaw_rad"])
    elif not use_rim and obj is not None and obj.get("curved_spine") and gmode in ("", "spine", "curved_spine"):
        s_xyz, s_yaw = select_curved_spine_grasp(obj["curved_spine"], adapter._table_z, adapter._home_yaw)
        adapter._held_rim_offset_xy = (s_xyz[:2] - p[:2]).copy()
        p = s_xyz
        spine_used = True
        if args.get("yaw_rad") in (None, "auto"):
            yaw = s_yaw
    elif not use_rim and obj is not None and obj.get("deformable_ridge") and gmode in ("", "ridge"):
        rg = obj["deformable_ridge"]
        r_xyz = np.asarray(rg["xyz"], dtype=np.float64)
        adapter._held_rim_offset_xy = (r_xyz[:2] - p[:2]).copy()
        p = r_xyz
        ridge_used = True
        if yaw is None:
            yaw = float(rg["yaw_rad"])
    elif obj is not None and args.get("start_xyz") is None and not use_rim:
        ray = adapter._view_ray_xy(p)
        if ray is not None and not bool(obj.get("is_hollow_open", False)):
            comp = float(args.get("depth_comp_m", min(0.015, 0.30 * min(float(he[0]), float(he[1])))))
            p[:2] += ray * comp
        if yaw is None:
            if max(float(he[0]), float(he[1])) > 1.25 * max(1e-4, min(float(he[0]), float(he[1]))):
                yaw = adapter._resolve_yaw("auto", obj)
            else:
                yaw = adapter._select_neighbor_clear_yaw(p[:2])

    if use_rim:
        rad = max(0.016, 0.78 * min(float(he[0]), float(he[1])))
        if rad <= 0.016 and min(he[0], he[1]) <= 0.0:
            return {"ok": False, "fault": {"kind": "InvalidTarget"}}
        rim_dir_raw = args.get("rim_dir_xy")
        if rim_dir_raw is not None:
            u = adapter._unit_vec(rim_dir_raw, 2)
            if u is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
        else:
            u = adapter._select_clear_rim_dir(p[:2], rad)
        rim_shift = u * rad
        p[:2] += rim_shift
        adapter._held_rim_offset_xy = rim_shift.copy()
        if yaw is None:
            raw_yaw = wrap_angle_rad(math.atan2(float(u[1]), float(u[0])))
            alt_yaw = wrap_angle_rad(raw_yaw + math.pi)
            yaw = raw_yaw if abs(wrap_angle_rad(raw_yaw - adapter._home_yaw)) <= abs(wrap_angle_rad(alt_yaw - adapter._home_yaw)) else alt_yaw

    tilt_deg = float(args["tilt_deg"]) if args.get("tilt_deg") is not None else None
    tilt_dir = float(args.get("tilt_dir_rad", 0.0))
    hover_z = max(p[2] + hz + 0.16, adapter._table_z + 0.24)
    top_pinch_floor = (float(p[2]) + hz - 0.028) if (hz >= 0.055 and not spine_used and not ridge_used) else (adapter._table_z + 0.008)
    grasp_z = (
        max(adapter._table_z + 0.018, p[2] + hz - 0.016 + float(args.get("grasp_z_offset", 0.0)))
        if use_rim
        else max(
            adapter._table_z + 0.008,
            top_pinch_floor,
            p[2] + (-0.004 if spine_used else (0.0 if ridge_used else min(0.012, hz * 0.15))) + float(args.get("grasp_z_offset", 0.0)),
        )
    )
    adapter._set_audit_context(active_target=req_lbl, phase="approach")
    adapter._set_gripper(False, 8)
    excl = [req_lbl] if req_lbl is not None else []
    waypoints, min_d, worst_link = adapter._plan_transit_waypoints((float(p[0]), float(p[1])), hover_z, exclude_labels=excl)
    if waypoints is None:
        blocker = diagnose_nearest_blocker((float(p[0]), float(p[1])), req_lbl, adapter._tags, adapter._last_clusters)
        if blocker and bool(args.get("allow_auto_clear", False)) and blocker.get("blocker_label") and not args.get("_clearing"):
            bl_lbl = str(blocker["blocker_label"])
            bl_meta = adapter._tags[bl_lbl]
            park_xyz = find_clear_parking_xyz(
                bl_meta["pos_world"],
                bl_meta["half_extents"],
                [(float(p[0]), float(p[1]))],
                adapter._last_clusters,
                adapter._table_z,
                adapter.profile.workspace_min_m,
                adapter.profile.workspace_max_m,
            )
            if park_xyz is not None:
                clr = adapter.execute_skill("carry", {"label": bl_lbl, "target_xyz": park_xyz, "_clearing": True})
                if clr.get("ok"):
                    adapter.observe_world()
                    return adapter.execute_skill("pick", {**args, "_clearing": True})
        return {
            "ok": False,
            "fault": {
                "kind": "BlockedBy" if blocker else "SweptCollision",
                "link": worst_link,
                "clearance_m": round(min_d, 4),
                "blocker": blocker,
            },
        }

    cur_ee = adapter._ee_pos()
    if float(cur_ee[2]) < hover_z - 0.04:
        waypoints = [np.array([cur_ee[0], cur_ee[1], hover_z], dtype=np.float64), *waypoints]
    hover_z = float(waypoints[-1][2])
    reached, stalled = adapter._move_blended_waypoints(
        waypoints,
        target_yaw_rad=yaw,
        target_tilt_deg=tilt_deg,
        target_tilt_dir_rad=tilt_dir,
        exclude_labels=excl,
    )
    if not reached:
        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}

    servo_info: dict[str, Any] = {"applied": False}
    if (
        bool(args.get("wrist_servo", adapter._wrist_servo))
        and not use_rim
        and not handle_req
        and not spine_used
        and not ridge_used
        and tilt_deg is None
    ):
        wr_f = adapter._capture_masked_wrist_rgbd()
        cur_caps, _, _ = extract_mujoco_arm_capsules(adapter._env.env.sim, adapter._grip_site_id)
        corr_xy, servo_info = compute_wrist_servo_xy_correction(
            adapter._rgbd,
            wr_f,
            adapter.profile,
            expected_xyz=p,
            cur_arm_caps=cur_caps,
            use_rim=use_rim,
        )
        if servo_info.get("applied"):
            p[:2] += corr_xy
            adapter._move_cartesian(
                np.array([p[0], p[1], hover_z]),
                target_yaw_rad=yaw,
                max_steps=30,
                allow_contact_stall=True,
            )

    adapter._set_audit_context(active_target=req_lbl, phase="grasp_close")
    reached_d, stalled_d = adapter._move_cartesian(
        np.array([p[0], p[1], grasp_z]),
        target_yaw_rad=yaw,
        target_tilt_deg=tilt_deg,
        target_tilt_dir_rad=tilt_dir,
        allow_contact_stall=True,
    )
    if not (reached_d or stalled_d):
        return {"ok": False, "fault": {"kind": "UnreachablePose"}}
    adapter._set_gripper(True, 18)
    adapter._held_payload_mass_kg = estimate_payload_mass_kg(he, is_thin_plate=False)
    adapter._held_half_extents = list(he)
    # Measured at grasp: how far the payload's bottom hangs below the EE, so placement can seat it on a surface.
    obj_center_z = float(obj["pos_world"][2]) if obj is not None else float(p[2])
    adapter._held_bottom_below_ee = float(adapter._ee_pos()[2]) - (obj_center_z - float(he[2]))
    adapter._set_audit_context(active_target=req_lbl, phase="carry")
    adapter._move_cartesian(
        np.array([p[0], p[1], hover_z + 0.06]),
        target_yaw_rad=yaw,
        target_tilt_deg=tilt_deg,
        target_tilt_dir_rad=tilt_dir,
        allow_contact_stall=True,
    )
    jaw_w = adapter._jaw_width_m()
    reported_mode = (
        "handle"
        if handle_req
        else ("curved_spine" if spine_used else ("ridge" if ridge_used else ("rim" if use_rim else "center")))
    )
    if jaw_w <= 0.0018:
        adapter._set_gripper(False, 8)
        adapter._clear_held_state()
        if retry_idx < max_pick_retries:
            adapter.observe_world()
            next_z_off = float(args.get("grasp_z_offset", 0.0)) - 0.002
            return adapter.execute_skill(
                "pick",
                {**args, "grasp_z_offset": next_z_off, "wrist_servo": True, "_pick_retry": retry_idx + 1},
            )
        adapter._record_current_frame(force=True)
        return {
            "ok": False,
            "fault": {"kind": "GripperEmpty", "jaw_width_m": round(jaw_w, 4), "retries": retry_idx},
            "grasp_mode": reported_mode,
            "steps": adapter._total_steps,
        }
    adapter._held_label = req_lbl
    adapter._held_initial_jaw_w = jaw_w
    if req_lbl is not None:
        orig_p = obj["pos_world"] if obj is not None else [float(p[0]), float(p[1]), float(p[2])]
        adapter._episodic.note_pickup(req_lbl, orig_p, adapter._total_steps)
    adapter._record_current_frame(force=True)
    return {
        "ok": True,
        "grasp_mode": reported_mode,
        "jaw_width_m": round(jaw_w, 4),
        "recovery_attempts": retry_idx,
        "wrist_servo": servo_info,
        "success": adapter.check_success(),
        "steps": adapter._total_steps,
    }
