"""Verified `place`, `carry`, and `insert` skills (with mid-transit slip & placement verification) for `LiberoAdapter`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from agent.platforms.affordance_grasps import compute_held_plate_hover_correction_xy, is_rolling_spheroid
from agent.platforms.arm_collision import extract_mujoco_arm_capsules
from agent.platforms.base import RobotProfile
from agent.platforms.fk_swept_guard import build_held_payload_local_capsules
from agent.platforms.rgbd_geometry import build_ee_rot, frame_points_world, measure_receptacle_floor_z
from agent.platforms.wrist_servo import spiral_insertion_offsets

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


SEAT_CLEARANCE_M = 0.008  # release gap above the measured floor


def _corridor_top_z(adapter: LiberoAdapter, start: np.ndarray, end: np.ndarray, ad: np.ndarray) -> float | None:
    """Highest observed surface below the EE path inside the corridor the held payload sweeps (start -> end)."""
    he = adapter._held_half_extents
    if he is None:
        return None
    radius = max(float(he[0]), float(he[1]))
    horiz = np.array([ad[0], ad[1], 0.0], dtype=np.float64)
    length = float(np.linalg.norm(horiz))
    if length < 1e-6:
        return None
    horiz /= length
    span = float(np.dot(end - start, horiz))
    pts = frame_points_world(adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size))
    rel = pts - start
    along = rel @ horiz
    lateral = np.abs(rel @ np.array([-horiz[1], horiz[0], 0.0]))
    in_corr = (along >= 0.0) & (along <= span + radius) & (lateral <= radius)
    in_corr &= (pts[:, 2] > adapter._table_z + 0.005) & (pts[:, 2] < float(end[2]))
    if int(in_corr.sum()) < 10:
        return None
    return float(np.percentile(pts[in_corr, 2], 98.0))


def _execute_directional_place(
    adapter: LiberoAdapter,
    args: dict[str, Any],
    *,
    dst: np.ndarray,
    yaw: float | None,
    tilt_deg: float | None,
    tilt_dir: float,
) -> dict[str, Any]:
    ad = adapter._unit_vec(args["approach_dir"], 3)
    if ad is None:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
    retract_m = float(args.get("retract_m", 0.18))
    dst_floor_z = float(dst[2])
    # Travel high enough that the payload's bottom clears the highest surface it will sweep over
    # (e.g. a microwave's entry lip), then lower onto the support only once inside.
    lip_z = _corridor_top_z(adapter, dst - ad * retract_m, dst, ad)
    if lip_z is not None and adapter._held_bottom_below_ee is not None:
        dst = dst.copy()
        dst[2] = max(dst_floor_z, lip_z + adapter._held_bottom_below_ee + SEAT_CLEARANCE_M)
    entry = dst - ad * retract_m
    high_entry = np.array([entry[0], entry[1], max(entry[2] + 0.14, adapter._table_z + 0.26)])
    reached, stalled = adapter._move_cartesian(
        high_entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir
    )
    if not reached:
        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
    reached_e, stalled_e = adapter._move_cartesian(
        entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir, allow_contact_stall=True
    )
    if not (reached_e or stalled_e):
        return {"ok": False, "fault": {"kind": "UnreachablePose"}}
    adapter._move_cartesian(
        dst,
        target_yaw_rad=yaw,
        target_tilt_deg=tilt_deg,
        target_tilt_dir_rad=tilt_dir,
        max_steps=90,
        allow_contact_stall=True,
    )
    if float(dst[2]) > dst_floor_z:
        here = adapter._ee_pos()
        adapter._move_cartesian(
            np.array([here[0], here[1], dst_floor_z]),
            target_yaw_rad=yaw,
            target_tilt_deg=tilt_deg,
            target_tilt_dir_rad=tilt_dir,
            max_steps=60,
            allow_contact_stall=True,
            max_step_speed=0.28,
        )
    ee_rel = adapter._ee_pos()
    release_xyz = [
        float(ee_rel[0] - adapter._held_rim_offset_xy[0]),
        float(ee_rel[1] - adapter._held_rim_offset_xy[1]),
        float(ee_rel[2]),
    ]
    adapter._set_gripper(False, 14)
    adapter._clear_held_state()
    adapter._move_cartesian(
        entry,
        target_yaw_rad=None,
        target_tilt_deg=None,
        max_steps=80,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._move_cartesian(
        high_entry,
        target_yaw_rad=None,
        target_tilt_deg=None,
        max_steps=65,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._move_cartesian(
        adapter._home_ee,
        target_yaw_rad=adapter._home_yaw,
        target_tilt_deg=0.0,
        max_steps=95,
        allow_contact_stall=True,
        min_steps_before_stall=35,
    )
    adapter._set_gripper(False, 6)
    adapter._record_current_frame(force=True)
    return {
        "ok": True,
        "release_xyz": [round(v, 4) for v in release_xyz],
        "success": adapter.check_success(),
        "steps": adapter._total_steps,
    }


def execute_place(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    dst = np.asarray(args["xyz"], dtype=np.float64).copy()
    dst[:2] += adapter._held_rim_offset_xy
    yaw = adapter._resolve_yaw(args.get("yaw_rad"))
    tilt_deg = float(args["tilt_deg"]) if args.get("tilt_deg") is not None else None
    tilt_dir = float(args.get("tilt_dir_rad", 0.0))
    scoop_hold = adapter._held_plate_scoop
    if scoop_hold is not None and tilt_deg is None:
        yaw, tilt_deg, tilt_dir = scoop_hold[0], scoop_hold[1], scoop_hold[2]
    if args.get("approach_dir") is not None:
        return _execute_directional_place(adapter, args, dst=dst, yaw=yaw, tilt_deg=tilt_deg, tilt_dir=tilt_dir)

    adapter._mid_transit_slip = False
    center_hover_z = max(
        dst[2] + (0.15 if scoop_hold is not None else 0.16),
        adapter._table_z + (0.212 if scoop_hold is not None else 0.28),
    )
    hover_z = center_hover_z
    adapter._last_ov_frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    excl_p = [lbl for lbl in [adapter._held_label, *adapter._active_support_labels] if lbl]
    cur_ee = adapter._ee_pos()
    cur_rot = adapter._ee_rot()
    payload_local: list[tuple[np.ndarray, np.ndarray, float]] | None = None
    if adapter._held_half_extents is not None:
        p_center = np.array(
            [
                cur_ee[0] - adapter._held_rim_offset_xy[0],
                cur_ee[1] - adapter._held_rim_offset_xy[1],
                cur_ee[2] - (0.092 if scoop_hold is not None else 0.010),
            ],
            dtype=np.float64,
        )
        payload_local = build_held_payload_local_capsules(
            cur_ee,
            cur_rot,
            p_center,
            adapter._held_half_extents,
            rim_offset_xy=adapter._held_rim_offset_xy if scoop_hold is not None else None,
        )

    use_yaw_tr = yaw if yaw is not None else adapter._ee_yaw()
    end_rot_tr = build_ee_rot(use_yaw_tr, float(tilt_deg or 0.0), float(tilt_dir))
    adapter._set_audit_context(
        active_target=adapter._held_label,
        active_supports=adapter._active_support_labels,
        phase="carry",
    )
    if scoop_hold is not None:
        fk_guard = adapter._get_fk_guard()
        waypoints = None
        last_fk_pl: dict[str, Any] | None = None
        mid_y = 0.5 * float(cur_ee[1] + dst[1])
        bow_back_x = max(adapter.profile.workspace_min_m[0] + 0.06, min(float(cur_ee[0]), float(dst[0])) - 0.058)
        cand_routes: list[tuple[float, list[np.ndarray]]] = [
            (center_hover_z, [np.array([dst[0], dst[1], center_hover_z], dtype=np.float64)]),
            (
                center_hover_z,
                [
                    np.array([bow_back_x, mid_y, center_hover_z + 0.008], dtype=np.float64),
                    np.array([dst[0], dst[1], center_hover_z], dtype=np.float64),
                ],
            ),
            (
                adapter._table_z + 0.236,
                [
                    np.array([cur_ee[0], cur_ee[1], adapter._table_z + 0.236], dtype=np.float64),
                    np.array([dst[0], dst[1], adapter._table_z + 0.236], dtype=np.float64),
                ],
            ),
            (
                adapter._table_z + 0.236,
                [
                    np.array([bow_back_x, mid_y, adapter._table_z + 0.238], dtype=np.float64),
                    np.array([dst[0], dst[1], adapter._table_z + 0.236], dtype=np.float64),
                ],
            ),
        ]
        for cand_hz, cand_wps in cand_routes:
            fk_tr = fk_guard.check_so3_trajectory(
                adapter._rgbd,
                adapter._last_ov_frame,
                adapter.profile,
                table_z=adapter._table_z,
                waypoints_pos=[cur_ee, *cand_wps],
                rot_start=cur_rot,
                rot_end=end_rot_tr,
                tags=adapter._tags,
                clusters=adapter._last_clusters,
                exclude_labels=excl_p,
                payload_local=payload_local,
                n_samples=9,
                min_clearance_m=0.012,
            )
            last_fk_pl = fk_tr
            if fk_tr.get("ok"):
                hover_z = cand_hz
                waypoints = cand_wps
                break
        if waypoints is None:
            fk_err = last_fk_pl or {
                "colliding_link": "held_payload",
                "obstacle_id": "corridor_blocker",
                "collision_z_m": round(adapter._table_z + 0.14, 3),
                "clearance_m": -0.01,
                "message": "REFUSED: carried plate collides in corridor",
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
            }
    else:
        waypoints, min_d, worst_link = adapter._plan_transit_waypoints(
            (float(dst[0]), float(dst[1])), hover_z, exclude_labels=excl_p
        )
        if waypoints is None:
            return {
                "ok": False,
                "fault": {"kind": "SweptCollision", "link": worst_link, "clearance_m": round(min_d, 4)},
            }
        if float(cur_ee[2]) < float(waypoints[0][2]) - 0.04:
            waypoints = [np.array([cur_ee[0], cur_ee[1], float(waypoints[0][2])], dtype=np.float64), *waypoints]

    hover_z = float(waypoints[-1][2])
    reached, stalled = adapter._move_blended_waypoints(
        waypoints,
        target_yaw_rad=yaw,
        target_tilt_deg=tilt_deg,
        target_tilt_dir_rad=tilt_dir,
        exclude_labels=excl_p,
        payload_local=payload_local,
        tol_m=0.024 if scoop_hold is not None else 0.012,
        check_mid_transit_slip=True,
    )
    if adapter._mid_transit_slip:
        return {
            "ok": False,
            "fault": {"kind": "MidTransitSlip", "label": adapter._held_label},
            "steps": adapter._total_steps,
        }
    if not reached and not (scoop_hold is not None and stalled):
        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}

    if scoop_hold is not None and hover_z > center_hover_z + 0.02:
        hover_z = center_hover_z
        adapter._move_cartesian(
            np.array([dst[0], dst[1], hover_z], dtype=np.float64),
            target_yaw_rad=yaw,
            target_tilt_deg=tilt_deg,
            target_tilt_dir_rad=tilt_dir,
            max_steps=65,
            tol_m=0.020,
            allow_contact_stall=True,
            max_step_speed=0.30,
            check_mid_transit_slip=True,
        )
        if adapter._mid_transit_slip:
            return {
                "ok": False,
                "fault": {"kind": "MidTransitSlip", "label": adapter._held_label},
                "steps": adapter._total_steps,
            }

    if scoop_hold is not None:
        ov_hover = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
        adapter._last_ov_frame = ov_hover
        cur_caps, cap_names, _ = extract_mujoco_arm_capsules(adapter._env.env.sim, adapter._grip_site_id)
        finger_idx = [idx for idx, nm in enumerate(cap_names) if "finger" in nm.lower()]
        finger_caps = cur_caps[finger_idx] if finger_idx else cur_caps[-2:]
        hover_prof = RobotProfile(
            name=adapter.profile.name,
            dof=adapter.profile.dof,
            table_z_m=adapter.profile.table_z_m,
            arm_base_xyz=adapter.profile.arm_base_xyz,
            gripper_max_width_m=adapter.profile.gripper_max_width_m,
            workspace_min_m=adapter.profile.workspace_min_m,
            workspace_max_m=(
                adapter.profile.workspace_max_m[0],
                adapter.profile.workspace_max_m[1],
                float(adapter._ee_pos()[2]) + 0.012,
            ),
            cameras=adapter.profile.cameras,
            depth_source=adapter.profile.depth_source,
        )
        _, hover_clusters = adapter._rgbd.extract_multiview_clusters(
            [ov_hover],
            hover_prof,
            cur_arm_caps=finger_caps,
            stride_px=2,
            voxel_size_m=0.007,
            robot_pad_m=0.012,
        )
        target_center_xy = dst[:2] - adapter._held_rim_offset_xy
        corr_xy = compute_held_plate_hover_correction_xy(
            hover_clusters,
            adapter._ee_pos(),
            target_center_xy,
            adapter._table_z,
        )
        if float(np.linalg.norm(corr_xy)) >= 0.004:
            dst[:2] += corr_xy
            adapter._move_cartesian(
                np.array([dst[0], dst[1], hover_z], dtype=np.float64),
                target_yaw_rad=yaw,
                target_tilt_deg=tilt_deg,
                target_tilt_dir_rad=tilt_dir,
                max_steps=50,
                tol_m=0.018,
                allow_contact_stall=True,
                min_steps_before_stall=35,
                max_step_speed=0.25,
                check_mid_transit_slip=True,
            )
            if adapter._mid_transit_slip:
                return {
                    "ok": False,
                    "fault": {"kind": "MidTransitSlip", "label": adapter._held_label},
                    "steps": adapter._total_steps,
                }

    target_z = max(adapter._table_z + (0.038 if scoop_hold is not None else 0.025), float(dst[2]))
    place_down_tilt = float(tilt_deg) if (scoop_hold is not None and tilt_deg is not None) else tilt_deg
    if scoop_hold is not None and adapter._last_ov_frame is not None:
        r_desc = build_ee_rot(
            yaw if yaw is not None else adapter._ee_yaw(),
            float(place_down_tilt or 0.0),
            float(tilt_dir),
        )
        fk_desc = adapter._get_fk_guard().check_so3_trajectory(
            adapter._rgbd,
            adapter._last_ov_frame,
            adapter.profile,
            table_z=adapter._table_z,
            waypoints_pos=[
                adapter._ee_pos(),
                np.array([dst[0], dst[1], target_z], dtype=np.float64),
            ],
            waypoints_rot=[adapter._ee_rot(), r_desc],
            rot_start=adapter._ee_rot(),
            rot_end=r_desc,
            tags=adapter._tags,
            clusters=adapter._last_clusters,
            exclude_labels=excl_p,
            payload_local=None,
            current_payload_mask=payload_local,
            n_samples=7,
            min_clearance_m=0.006,
        )
        if not fk_desc.get("ok"):
            return {
                "ok": False,
                "fault": {
                    "kind": "WristSweptCollision",
                    "colliding_link": fk_desc["colliding_link"],
                    "obstacle_id": fk_desc["obstacle_id"],
                    "collision_z_m": fk_desc["collision_z_m"],
                    "clearance_m": fk_desc["clearance_m"],
                    "message": fk_desc["message"],
                },
            }

    adapter._set_audit_context(
        active_target=adapter._held_label,
        active_supports=adapter._active_support_labels,
        phase="touchdown",
    )
    reached_pl, stalled_pl = adapter._move_cartesian(
        np.array([dst[0], dst[1], target_z]),
        target_yaw_rad=yaw,
        target_tilt_deg=place_down_tilt,
        target_tilt_dir_rad=tilt_dir,
        max_steps=115,
        tol_m=0.012,
        allow_contact_stall=True,
        min_steps_before_stall=75 if scoop_hold is not None else 0,
        max_step_speed=0.28 if (scoop_hold is not None or bool(args.get("gentle_touchdown", False))) else None,
    )
    if stalled_pl and not reached_pl and bool(args.get("spiral_search", False)):
        if float(adapter._ee_pos()[2]) > target_z + 0.015:
            for off_xy in spiral_insertion_offsets():
                r_sp, _ = adapter._move_cartesian(
                    np.array([dst[0] + off_xy[0], dst[1] + off_xy[1], target_z]),
                    target_yaw_rad=yaw,
                    max_steps=22,
                    allow_contact_stall=True,
                )
                if r_sp or float(adapter._ee_pos()[2]) <= target_z + 0.012:
                    break
    if adapter._held_rolling:
        adapter._set_gripper(True, 6)
    ee_rel = adapter._ee_pos()
    release_xyz = [
        float(ee_rel[0] - adapter._held_rim_offset_xy[0]),
        float(ee_rel[1] - adapter._held_rim_offset_xy[1]),
        float(ee_rel[2]),
    ]
    released_lbl = adapter._held_label
    retract_xy = (float(dst[0]), float(dst[1]))
    adapter._set_gripper(False, 18 if (adapter._held_rolling or scoop_hold is not None) else 14)
    adapter._set_audit_context(
        active_target=released_lbl,
        active_supports=adapter._active_support_labels,
        phase="retract",
    )
    if scoop_hold is not None:
        out_xy = scoop_hold[3]
        clear_pt = np.array(
            [ee_rel[0] + out_xy[0] * 0.032, ee_rel[1] + out_xy[1] * 0.032, ee_rel[2] + 0.038],
            dtype=np.float64,
        )
        retract_xy = (float(ee_rel[0] + out_xy[0] * 0.050), float(ee_rel[1] + out_xy[1] * 0.050))
        adapter._move_cartesian(
            clear_pt,
            target_yaw_rad=yaw,
            target_tilt_deg=place_down_tilt,
            target_tilt_dir_rad=tilt_dir,
            max_steps=65,
            allow_contact_stall=True,
            max_step_speed=0.36,
        )
    aud = adapter._contact_auditor
    if adapter._active_support_labels and aud is not None:
        phys_rel = adapter._held_audit_phys_target or adapter._resolve_audit_label(released_lbl, release_xyz)
        if phys_rel is not None:
            aud.mark_settled_in_stack(phys_rel)
        for sup_lbl in adapter._active_support_labels:
            phys_sup = adapter._resolve_audit_label(sup_lbl)
            if phys_sup is not None:
                aud.mark_settled_in_stack(phys_sup)
    adapter._held_audit_phys_target = None
    adapter._clear_held_state()
    # Lift vertically out of the receptacle/object before rotating wrist yaw back to home so open
    # fingers never jam sideways against container rims and abort retract prematurely.
    adapter._move_cartesian(
        np.array([retract_xy[0], retract_xy[1], hover_z]),
        target_yaw_rad=None,
        target_tilt_deg=None,
        max_steps=65,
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
    adapter._set_gripper(False, 6)
    adapter._record_current_frame(force=True)
    return {
        "ok": True,
        "release_xyz": [round(v, 4) for v in release_xyz],
        "success": adapter.check_success(),
        "steps": adapter._total_steps,
    }


def _select_deconflicted_drop_xy(
    adapter: LiberoAdapter,
    dp: np.ndarray,
    dhe: list[float] | np.ndarray,
    dst_obj: dict[str, Any],
    src_label: Any,
    dst_label: Any,
    src_he: list[float],
) -> tuple[float, float]:
    """Offset placement XY inside/on `dst_obj` away from items already resting there."""
    d_rx = float(dhe[0])
    d_ry = float(dhe[1])
    occupants: list[tuple[float, float, float]] = []
    for olbl, meta in adapter._tags.items():
        if olbl in (src_label, dst_label):
            continue
        if meta.get("is_container") or meta.get("region_anchor") or olbl == adapter._held_label:
            continue
        op = meta.get("pos_world")
        ohe = meta.get("half_extents")
        if op is None or ohe is None:
            continue
        ox, oy, oz = float(op[0]), float(op[1]), float(op[2])
        if abs(ox - float(dp[0])) <= d_rx + 0.035 and abs(oy - float(dp[1])) <= d_ry + 0.035:
            if oz >= float(dp[2]) - float(dhe[2]) - 0.03:
                occupants.append((ox, oy, max(0.025, max(float(ohe[0]), float(ohe[1])))))
    if not occupants:
        return float(dp[0]), float(dp[1])

    hollow = bool(dst_obj.get("is_hollow_open", False)) or (bool(dst_obj.get("is_container", False)) and float(dhe[2]) >= 0.038)
    s_rad = max(0.018, 0.55 * min(float(src_he[0]), float(src_he[1])))
    if bool(dst_obj.get("is_thin_plate", False)):
        max_rx = min(0.035, max(0.012, 0.30 * d_rx))
        max_ry = min(0.035, max(0.012, 0.30 * d_ry))
    else:
        max_rx = max(0.015, d_rx - s_rad) if hollow else max(0.025, 0.65 * d_rx)
        max_ry = max(0.015, d_ry - s_rad) if hollow else max(0.025, 0.65 * d_ry)
    best_xy = (float(dp[0]), float(dp[1]))
    best_score = -1e9
    for kx in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for ky in (-1.0, -0.5, 0.0, 0.5, 1.0):
            cx = float(dp[0]) + kx * max_rx
            cy = float(dp[1]) + ky * max_ry
            min_clear = min(float(np.hypot(cx - ox, cy - oy)) - orad for ox, oy, orad in occupants)
            center_pen = 0.15 * float(np.hypot(kx, ky))
            sc = min_clear - center_pen
            if sc > best_score:
                best_score = sc
                best_xy = (cx, cy)
    return best_xy


def _resolve_relative_target_xyz(
    adapter: LiberoAdapter,
    dst_obj: dict[str, Any],
    src_he: list[float],
    relation: str,
    offset_m: Any,
) -> list[float]:
    right_u, front_u = adapter._camera_axes_xy()
    rel_key = relation.strip().lower().replace(" ", "_")
    dir_map = {
        "right_of": right_u,
        "right": right_u,
        "left_of": -right_u,
        "left": -right_u,
        "in_front_of": front_u,
        "front": front_u,
        "behind": -front_u,
        "back": -front_u,
    }
    vec = dir_map.get(rel_key)
    if vec is None:
        raise ValueError(f"Unsupported placement relation {relation!r}")
    dp = np.asarray(dst_obj["pos_world"], dtype=np.float64)
    dhe = dst_obj["half_extents"]
    default_dist = max(0.095, max(float(dhe[0]), float(dhe[1])) + max(float(src_he[0]), float(src_he[1])) + 0.045)
    dist = float(offset_m) if offset_m is not None else default_dist
    drop_z = max(adapter._table_z + float(src_he[2]) + 0.008, adapter._table_z + 0.025)
    return [float(dp[0] + vec[0] * dist), float(dp[1] + vec[1] * dist), float(drop_z)]


def _measure_floor(adapter: LiberoAdapter, dst_obj: dict[str, Any]) -> float | None:
    q = dst_obj.get("quat_world") or [1.0, 0.0, 0.0, 0.0]
    yaw = 2.0 * math.atan2(float(q[3]), float(q[0]))
    frame = adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size)
    return measure_receptacle_floor_z(
        frame, list(dst_obj["pos_world"]), list(dst_obj["half_extents"]), yaw, adapter._table_z
    )


def execute_carry_or_insert(adapter: LiberoAdapter, name: str, args: dict[str, Any]) -> dict[str, Any]:
    src_label = args.get("label") or args.get("source_label")
    dst_label = args.get("target_label") or args.get("receptacle_label")
    if src_label is not None and str(src_label) not in adapter._tags and args.get("start_xyz") is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    src_obj = adapter._tags.get(str(src_label)) if src_label is not None else None
    src_he = list(src_obj["half_extents"]) if src_obj is not None else [0.02, 0.02, 0.02]
    src_is_plate = bool(src_obj.get("is_thin_plate")) if src_obj is not None else False
    src_is_rolling = is_rolling_spheroid(src_he) if src_obj is not None else False
    relation = str(args["relation"]).strip() if args.get("relation") is not None else ""
    gentle_touchdown = False
    receptacle_floor_z: float | None = None

    if dst_label and dst_label in adapter._tags:
        dst_obj = adapter._tags[str(dst_label)]
        dp = np.asarray(dst_obj["pos_world"], dtype=np.float64).copy()
        dhe = dst_obj["half_extents"]
        if relation:
            dst_xyz = _resolve_relative_target_xyz(adapter, dst_obj, src_he, relation, args.get("offset_m"))
            gentle_touchdown = True
        else:
            tx, ty = _select_deconflicted_drop_xy(adapter, dp, dhe, dst_obj, src_label, dst_label, src_he)
            if (tx, ty) == (float(dp[0]), float(dp[1])) and float(dhe[2]) >= 0.035 and (
                dst_obj.get("is_container") or min(float(dhe[0]), float(dhe[1])) > 0.055
            ):
                ray = adapter._view_ray_xy(dp)
                if ray is not None:
                    tx += float(ray[0]) * min(0.015, 0.18 * min(float(dhe[0]), float(dhe[1])))
                    ty += float(ray[1]) * min(0.015, 0.18 * min(float(dhe[0]), float(dhe[1])))
            dst_is_flat_small_or_tall = (
                (not bool(dst_obj.get("is_thin_plate")) and float(dhe[2]) < 0.038)
                or (float(dhe[0]) < 0.085 and float(dhe[1]) < 0.085 and float(src_he[2]) >= 0.030)
            )
            if src_is_plate:
                drop_z = max(adapter._table_z + 0.038, float(dp[2]) + 0.025)
            elif src_is_rolling:
                drop_z = float(dp[2]) + float(src_he[2]) + 0.006
            elif dst_is_flat_small_or_tall:
                drop_z = float(dp[2]) + float(dhe[2]) + max(0.012, min(0.022, float(src_he[2]) * 0.40))
                gentle_touchdown = True
            else:
                drop_z = float(dp[2]) + float(dhe[2]) + (0.045 if name == "insert" or dst_obj.get("is_container") else 0.030)
            dst_xyz = [tx, ty, drop_z]
            if dst_obj.get("is_container") and not src_is_plate and not src_is_rolling:
                floor_z = _measure_floor(adapter, dst_obj)
                rim_z = float(dp[2]) + float(dhe[2])
                # Only deep receptacles (walls taller than the payload) need seating; on shallow ones
                # the rim release is already a short drop and lowering further risks the hand on the rim.
                if floor_z is not None and rim_z - floor_z > 2.0 * float(src_he[2]):
                    receptacle_floor_z = floor_z
    elif args.get("target_xyz") is not None:
        dst_xyz = [float(v) for v in args["target_xyz"]]
        gentle_touchdown = True
    else:
        return {"ok": False, "fault": {"kind": "InvalidTarget"}}

    carry_retry = int(args.get("_carry_retry", 0))
    max_carry_retries = int(args.get("max_retries", 2))
    adapter._active_support_labels = {str(dst_label)} if (dst_label and not relation) else set()

    pick_args: dict[str, Any] = {
        "yaw_rad": args.get("pick_yaw_rad", args.get("yaw_rad")),
        "grasp_z_offset": args.get("grasp_z_offset", 0.0),
        "max_retries": max_carry_retries,
    }
    for k in (
        "grasp_mode",
        "rim_dir_xy",
        "scoop_out_xy",
        "auto_select_clear_azimuth",
        "tilt_deg",
        "tilt_dir_rad",
        "start_xyz",
        "depth_comp_m",
        "half_extents",
        "allow_auto_clear",
        "wrist_servo",
    ):
        if args.get(k) is not None:
            pick_args[k] = args[k]
    if src_label is not None:
        pick_args["label"] = str(src_label)
    if src_is_plate:
        pick_args["_place_target_xyz"] = dst_xyz
        pick_args["_place_exclude_labels"] = [str(dst_label)] if dst_label else []

    r_pick = adapter.execute_skill("pick", pick_args)
    if not r_pick.get("ok"):
        adapter._active_support_labels = set()
        return r_pick
    bottom_below_ee = adapter._held_bottom_below_ee
    if receptacle_floor_z is not None and bottom_below_ee is not None:
        # Seat the payload on the measured floor instead of dropping it from the rim; the contact
        # stall in the touchdown move stops the descent if the floor is reached earlier.
        seat_z = receptacle_floor_z + bottom_below_ee + SEAT_CLEARANCE_M
        dst_xyz = [dst_xyz[0], dst_xyz[1], min(float(dst_xyz[2]), seat_z)]
        gentle_touchdown = True
    place_args: dict[str, Any] = {
        "xyz": dst_xyz,
        "yaw_rad": args.get("place_yaw_rad", args.get("yaw_rad")),
        "spiral_search": bool(args.get("spiral_search", name == "insert")),
        "gentle_touchdown": gentle_touchdown,
    }
    for k in ("approach_dir", "retract_m", "tilt_deg", "tilt_dir_rad"):
        if args.get(k) is not None:
            place_args[k] = args[k]
    res = adapter.execute_skill("place", place_args)
    adapter._active_support_labels = set()

    if not res.get("ok") and res.get("fault", {}).get("kind") == "MidTransitSlip":
        adapter._set_gripper(False, 8)
        adapter._clear_held_state()
        cur_p = adapter._ee_pos()
        adapter._move_cartesian(
            np.array([cur_p[0], cur_p[1], max(float(cur_p[2]) + 0.06, adapter._table_z + 0.25)], dtype=np.float64),
            target_yaw_rad=adapter._home_yaw,
            target_tilt_deg=0.0,
            allow_contact_stall=True,
        )
        adapter.observe_world()
        if carry_retry < max_carry_retries and src_label is not None:
            return adapter.execute_skill("carry", {**args, "_carry_retry": carry_retry + 1})
        return res

    if res.get("ok") and src_label is not None and str(src_label) in adapter._tags:
        rel = res["release_xyz"]
        adapter._tags[str(src_label)]["pos_world"] = [
            float(rel[0]),
            float(rel[1]),
            float(adapter._tags[str(src_label)]["pos_world"][2]),
        ]
        adapter.observe_world()
        if (
            not src_is_plate
            and dst_label
            and str(dst_label) in adapter._tags
            and not relation
            and bool(args.get("verify_placement", True))
            and not args.get("_clearing")
        ):
            s_meta = adapter._tags.get(str(src_label))
            d_meta = adapter._tags.get(str(dst_label))
            if s_meta is not None and d_meta is not None and s_meta.get("visibility") == "Visible":
                s_xy = np.asarray(s_meta["pos_world"][:2], dtype=np.float64)
                d_xy = np.asarray(d_meta["pos_world"][:2], dtype=np.float64)
                d_rad = max(float(d_meta["half_extents"][0]), float(d_meta["half_extents"][1]))
                if float(np.linalg.norm(s_xy - d_xy)) > d_rad + 0.055:
                    if carry_retry < max_carry_retries:
                        return adapter.execute_skill("carry", {**args, "_carry_retry": carry_retry + 1})
                    return {
                        "ok": False,
                        "fault": {
                            "kind": "PlacementVerificationFailed",
                            "label": str(src_label),
                            "target": str(dst_label),
                        },
                        "steps": adapter._total_steps,
                    }
    return res
