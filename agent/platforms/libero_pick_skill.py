"""Verified `tag_object` and `pick` skills (including oblique `SO(3)` plate scoop) for `LiberoAdapter`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from agent.platforms.affordance_grasps import is_rolling_spheroid, rank_plate_scoop_candidates
from agent.platforms.planner_bridge import diagnose_nearest_blocker, find_clear_parking_xyz
from agent.platforms.rgbd_geometry import build_ee_rot
from agent.platforms.tag_tracker import build_tag_entry
from agent.platforms.skill_runner import _apply_held, run_skill_program
from agent.platforms.trajectory_profiler import estimate_payload_mass_kg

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


def _object_view(obj: dict[str, Any] | None) -> dict[str, Any] | None:
    """Tracked object in the Rust pick program's `ObjectView` shape."""
    if obj is None:
        return None

    def _aff(key: str) -> dict[str, Any] | None:
        a = obj.get(key)
        if not isinstance(a, dict) or a.get("xyz") is None or a.get("yaw_rad") is None:
            return None
        return {"xyz": [float(v) for v in a["xyz"][:3]], "yaw_rad": float(a["yaw_rad"])}

    return {
        "pos_world": [float(v) for v in obj["pos_world"][:3]],
        "half_extents": [float(v) for v in obj["half_extents"][:3]],
        "quat_world": [float(v) for v in obj.get("quat_world", [1.0, 0.0, 0.0, 0.0])[:4]],
        "is_thin_plate": bool(obj.get("is_thin_plate", False)),
        "is_container": bool(obj.get("is_container", False)),
        "is_hollow_open": bool(obj.get("is_hollow_open", False)),
        "handle_grasp": _aff("handle_grasp"),
        "curved_spine": _aff("curved_spine"),
        "deformable_ridge": _aff("deformable_ridge"),
    }


def _pick_scene(adapter: LiberoAdapter) -> dict[str, Any]:
    sim = adapter._env.env.sim
    cid = sim.model.camera_name2id("agentview")
    held = adapter._tags.get(adapter._held_label) if adapter._held_label is not None else None
    return {
        "table_z": float(adapter._table_z),
        "gripper_max_width_m": float(adapter.profile.gripper_max_width_m),
        "home_yaw": float(adapter._home_yaw),
        "ee_pos": [float(v) for v in adapter._ee_pos()],
        "ee_yaw": float(adapter._ee_yaw()),
        "camera_xyz": [float(v) for v in sim.data.cam_xpos[cid]] if cid >= 0 else None,
        "clusters": [
            {"centroid": [float(v) for v in c["centroid"][:3]], "half_extents": [float(v) for v in c["half_extents"][:3]]}
            for c in adapter._last_clusters
        ],
        "wrist_servo_default": bool(adapter._wrist_servo),
        "held_object": _object_view(held),
    }


def _handle_blocked_transit(
    adapter: LiberoAdapter, args: dict[str, Any], req_lbl: str | None, fault: dict[str, Any]
) -> dict[str, Any]:
    """Attribute a blocked approach to the nearest obstacle and optionally park it out of the way."""
    xy = (float(fault["xy"][0]), float(fault["xy"][1]))
    blocker = diagnose_nearest_blocker(xy, req_lbl, adapter._tags, adapter._last_clusters)
    if blocker and bool(args.get("allow_auto_clear", False)) and blocker.get("blocker_label") and not args.get("_clearing"):
        bl_lbl = str(blocker["blocker_label"])
        bl_meta = adapter._tags[bl_lbl]
        park_xyz = find_clear_parking_xyz(
            bl_meta["pos_world"],
            bl_meta["half_extents"],
            [xy],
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
            "link": fault["link"],
            "clearance_m": fault["clearance_m"],
            "blocker": blocker,
        },
    }


def execute_pick(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    """Pick: decisions run in the Rust `pick` skill program; this executes its primitives on LIBERO."""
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

    step = run_skill_program(
        adapter,
        "pick",
        {"label": req_lbl, "object": _object_view(obj), "scene": _pick_scene(adapter), "args": args},
        target_label=req_lbl,
    )
    kind = step["step"]
    if kind == "delegate":
        he = [float(v) for v in obj["half_extents"]] if obj is not None else [float(v) for v in args["half_extents"][:3]]
        adapter._clear_held_state()
        adapter._held_rolling = min(he[0], he[1]) > 0.015 and is_rolling_spheroid(he)
        return _execute_plate_scoop_pick(
            adapter,
            args,
            req_lbl=req_lbl,
            p=p,
            he=he,
            obj=obj,
            retry_idx=int(args.get("_pick_retry", 0)),
            max_pick_retries=int(args.get("max_retries", 2)),
        )
    if kind == "restart":
        adapter.observe_world()
        return adapter.execute_skill("pick", {**args, **step["overrides"]})
    if kind == "fail":
        fault = step["fault"]
        if fault["kind"] == "TransitBlocked":
            return _handle_blocked_transit(adapter, args, req_lbl, fault)
        if fault["kind"] == "GripperEmpty":
            adapter._record_current_frame(force=True)
            return {"ok": False, "fault": fault, **(step.get("report") or {}), "steps": adapter._total_steps}
        return {"ok": False, "fault": fault}

    _apply_held(adapter, step["report"]["held"])
    if req_lbl is not None:
        orig_p = obj["pos_world"] if obj is not None else [float(p[0]), float(p[1]), float(p[2])]
        adapter._episodic.note_pickup(req_lbl, orig_p, adapter._total_steps)
    adapter._record_current_frame(force=True)
    return {
        "ok": True,
        **step["report"]["report"],
        "success": adapter.check_success(),
        "steps": adapter._total_steps,
    }
