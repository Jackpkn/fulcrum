"""`place`, `carry` and `insert` for `LiberoAdapter`.

Decisions run in the Rust place/carry skill programs (`fulcrum-control` `skills::place_program`); this module
packages the held-object and scene state and executes their primitives on LIBERO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent.platforms.libero_pick_skill import _pick_scene
from agent.platforms.scene_change import SceneRef
from agent.platforms.skill_runner import run_skill_program
from agent.scene_predicates import pose_known

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


def _terminal(adapter: LiberoAdapter, step: dict[str, Any]) -> dict[str, Any]:
    """Map a program's terminal step to the skill result; `null` success/steps are filled in here."""
    if step["step"] == "done":
        out = dict(step["report"])
    elif step["step"] == "fail":
        out = {"ok": False, "fault": step["fault"], **(step.get("report") or {})}
    else:
        raise RuntimeError(f"unexpected terminal step {step['step']!r}")
    # A skill reports only what its own sensing established; the simulator's task check is the grader's, never
    # the planner's (it would leak ground truth into the VLM's executor reports).
    if out.get("success", False) is None:
        del out["success"]
    if "steps" in out and out["steps"] is None:
        out["steps"] = adapter._total_steps
    return out


def _held_view(adapter: LiberoAdapter) -> dict[str, Any]:
    scoop = adapter._held_plate_scoop
    he = adapter._held_half_extents
    bottom = adapter._held_bottom_below_ee
    return {
        "label": adapter._held_label,
        "rim_offset_xy": [float(v) for v in adapter._held_rim_offset_xy[:2]],
        "half_extents": None if he is None else [float(v) for v in he[:3]],
        "bottom_below_ee_m": None if bottom is None else float(bottom),
        "rolling": bool(adapter._held_rolling),
        "plate_scoop": None if scoop is None else [float(scoop[0]), float(scoop[1]), float(scoop[2]), float(scoop[3][0]), float(scoop[3][1])],
    }


def execute_place(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    step = run_skill_program(
        adapter,
        "place",
        {
            "scene": _pick_scene(adapter),
            "held": _held_view(adapter),
            "supports": [str(v) for v in adapter._active_support_labels],
            "workspace_min": [float(v) for v in adapter.profile.workspace_min_m],
            "args": args,
        },
        target_label=adapter._held_label,
    )
    return _terminal(adapter, step)


def _tag_view(meta: dict[str, Any], *, beside: bool = False) -> dict[str, Any]:
    # Beside a loaded support, clear the full stack. For placement on it,
    # retain the original surface plane and never promote a merged item.
    if beside and "_occupied_bounds" in meta:
        meta = {**meta, **meta["_occupied_bounds"]}
    pos, he, quat = meta.get("pos_world"), meta.get("half_extents"), meta.get("quat_world")
    return {
        "pos_world": None if pos is None else [float(v) for v in pos[:3]],
        "half_extents": None if he is None else [float(v) for v in he[:3]],
        "quat_world": [float(v) for v in quat[:4]] if quat else None,
        "is_container": bool(meta.get("is_container")),
        "region_anchor": bool(meta.get("region_anchor")),
        "is_thin_plate": bool(meta.get("is_thin_plate")),
        "is_hollow_open": bool(meta.get("is_hollow_open")),
    }


def _scene_ref(adapter: LiberoAdapter, item: Any, target: Any) -> SceneRef | None:
    """Remember the scene before the pick, to tell afterwards where the object went."""
    if item not in adapter._tags or target not in adapter._tags or adapter._held_label is not None:
        return None
    return SceneRef(
        adapter.capture_rgbd("agentview", adapter._cam_size, adapter._cam_size),
        adapter._all_arm_capsules(include_fingers=True),
        dict(adapter._tags[item]),
        dict(adapter._tags[target]),
        float(adapter._table_z),
    )


def execute_carry_or_insert(adapter: LiberoAdapter, name: str, args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("target_label") or args.get("receptacle_label")
    if not pose_known(adapter._tags.get(target, {})):
        return {"ok": False, "fault": {"kind": "TrackingLost", "label": target}}
    right_u, front_u = adapter._camera_axes_xy()
    step = run_skill_program(
        adapter,
        name,
        {
            "name": name,
            "scene": _pick_scene(adapter),
            "tags": {
                str(lbl): _tag_view(meta, beside=lbl == target and bool(args.get("relation")))
                for lbl, meta in adapter._tags.items()
            },
            "held_label": adapter._held_label,
            "held_bottom_below_ee_m": adapter._held_bottom_below_ee,
            "camera_axes_xy": [[float(v) for v in right_u], [float(v) for v in front_u]],
            "args": args,
        },
        target_label=adapter._held_label,
        scene_ref=_scene_ref(adapter, args.get("label") or args.get("source_label"), target),
    )
    return _terminal(adapter, step)
