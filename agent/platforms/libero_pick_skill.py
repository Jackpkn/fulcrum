"""Verified `tag_object` and `pick` skills for `LiberoAdapter`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from agent.platforms.planner_bridge import diagnose_nearest_blocker, find_clear_parking_xyz
from agent.platforms.rgbd_geometry import pixel_footprint_m
from agent.platforms.tag_tracker import NEAR_HALF, build_tag_entry, reconcile_tracked_tags
from agent.platforms.skill_runner import _apply_held, run_skill_program

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


def _box_clusters(adapter: LiberoAdapter, frame: Any, box: tuple[int, ...]) -> list[dict]:
    h, w = frame.depth_m.shape[:2]
    u0, v0, u1, v1 = box
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[v0:v1, u0:u1] = 1
    _, sub_clusters = adapter._rgbd.extract_clusters(
        frame, adapter.profile, mask_u8=mask, stride_px=1, voxel_size_m=0.007
    )
    return sub_clusters


def _reacquire_box(adapter: LiberoAdapter, label: str) -> None:
    """After an empty grasp, re-segment the fresh frame if the global cluster swallowed the target."""
    meta = adapter._tags.get(label)
    box = getattr(adapter, "_tag_boxes", {}).get(label)
    if not meta or not meta.get("region_anchor") or meta.get("visibility") != "Occluded" or not box:
        return
    frame = adapter._last_ov_frame
    if frame is None:
        return
    h, w = frame.depth_m.shape[:2]
    bounds = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
    # The same object, unmoved: its centre lies inside the tag's own box, and its extents are no larger than the
    # tag's and at least the near half of them, each within one depth sample.
    he = np.asarray(meta["half_extents"], dtype=float)
    sample_m = pixel_footprint_m(frame, meta["pos_world"])
    candidates = [
        c for c in _box_clusters(adapter, frame, bounds)
        if (np.abs(np.subtract(c["centroid"], meta["pos_world"])) <= he).all()
        and (NEAR_HALF * he - sample_m <= np.asarray(c["half_extents"])).all()
        and (np.asarray(c["half_extents"]) <= he + sample_m).all()
    ]
    if len(candidates) == 1:
        # Use the original appearance signature as well. Do not retag a replacement.
        reconcile_tracked_tags({label: meta}, candidates, held_label=None, jaw_width_m=adapter._jaw_width_m())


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
        sub_clusters = _box_clusters(adapter, frame, (u0, v0, u1, v1))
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
    remember = getattr(adapter, "_unmoved", None)
    if remember is not None and adapter._last_ov_frame is not None:
        # Before any motion: once something touches the object it is no longer segmented alone.
        robot = adapter._all_arm_capsules(include_fingers=True)
        remember.remember(label, tag_entry, adapter._last_ov_frame, robot, adapter._table_z)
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
        "plate_lip": _plate_lip(obj.get("plate_lip")),
    }


def _plate_lip(lip: Any) -> dict[str, Any] | None:
    if not isinstance(lip, dict):
        return None
    xyz = lip.get("xyz")
    tilt = lip.get("tilt_rad")
    return {
        "xyz": None if xyz is None else [float(v) for v in xyz[:3]],
        "tilt_rad": None if tilt is None else float(tilt),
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
        "arm_base_xyz": [float(v) for v in adapter.profile.arm_base_xyz[:3]],
        "home_ee": [float(v) for v in adapter._home_ee[:3]],
        "fingertip_reach_m": adapter._fingertip_reach_m(),
        "camera_focal_px": float(min(frame.fx, frame.fy)) if (frame := adapter._last_ov_frame) is not None else 0.0,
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
    if req_lbl in adapter._tags and adapter._tags[req_lbl].get("visibility", "Visible") != "Visible":
        return {"ok": False, "fault": {"kind": "TrackingLost", "label": req_lbl}}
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
    if kind == "restart":
        adapter.observe_world()
        if req_lbl:
            _reacquire_box(adapter, req_lbl)
        return adapter.execute_skill("pick", {**args, **step["overrides"]})
    if kind == "fail":
        fault = step["fault"]
        if fault["kind"] == "TransitBlocked":
            return _handle_blocked_transit(adapter, args, req_lbl, fault)
        report = step.get("report") or {}
        if fault["kind"] == "GripperEmpty" and report.get("grasp_mode") != "plate_scoop":
            adapter._record_current_frame(force=True)
        if not report:
            return {"ok": False, "fault": fault}
        return {"ok": False, "fault": fault, **report, "steps": adapter._total_steps}

    _apply_held(adapter, step["report"]["held"])
    if req_lbl is not None:
        orig_p = obj["pos_world"] if obj is not None else [float(p[0]), float(p[1]), float(p[2])]
        adapter._episodic.note_pickup(req_lbl, orig_p, adapter._total_steps)
    adapter._record_current_frame(force=True)
    return {
        "ok": True,
        **step["report"]["report"],
        "steps": adapter._total_steps,
    }
