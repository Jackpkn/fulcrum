"""Non-prehensile and articulated skills (`push`, `press`, `twist`, `pull_articulated`) for `LiberoAdapter`.

Decisions run in the Rust contact skill programs (`fulcrum-control` `skills::contact_program`); this module
resolves the target and executes their primitives on LIBERO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent.platforms.libero_pick_skill import _object_view, _pick_scene
from agent.platforms.skill_runner import run_skill_program

if TYPE_CHECKING:
    from agent.platforms.libero_adapter import LiberoAdapter


def _run_contact(adapter: LiberoAdapter, name: str, args: dict[str, Any], label_key: str = "label") -> dict[str, Any]:
    resolved = adapter._resolve_point(args, label_key)
    if resolved is None:
        return {"ok": False, "fault": {"kind": "TrackingLost"}}
    p, obj = resolved
    label = str(args[label_key]) if args.get(label_key) is not None else None
    step = run_skill_program(
        adapter,
        name,
        {"point": [float(v) for v in p[:3]], "object": _object_view(obj), "scene": _pick_scene(adapter), "args": args},
        target_label=label,
    )
    if step["step"] != "done":
        return {"ok": False, "fault": step.get("fault", {"kind": "ProtocolError", "step": step["step"]})}
    return {**step["report"], "success": adapter.check_success(), "steps": adapter._total_steps}


def execute_push(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "push", args)


def execute_press(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "press", args)


def execute_twist(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "twist", args)


def execute_pull_articulated(adapter: LiberoAdapter, args: dict[str, Any]) -> dict[str, Any]:
    return _run_contact(adapter, "pull_articulated", args, "handle_label")
