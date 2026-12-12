"""Unit & concurrency tests for 3D scene predicates, SO(3) wrist tilt geometry,
delayed plan reconciliation, and EventDrivenAsyncOrchestrator (including fault interrupts).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from agent.async_orchestrator import EventDrivenAsyncOrchestrator, PlanOp, reconcile_delayed_plan
from agent.platforms.tag_tracker import visual_signature
from agent.platforms.base import PlatformAdapter, RgbdFrame, RobotProfile
from agent.platforms.rgbd_geometry import build_ee_rot, so3_rot_error
from agent.scene_predicates import (
    compute_containment_relations,
    enrich_world_state,
    evaluate_goal_ledger,
    format_stateless_snapshot,
)


def test_3d_containment_predicates_and_stateless_snapshot() -> None:
    world = {
        "task": "put soup in basket and mug on plate",
        "table_z": 0.42,
        "total_steps": 120,
        "telemetry": {"ee_pos": [0.0, 0.0, 0.7], "ee_yaw_rad": 1.57, "gripper_closed": False, "jaw_width_m": 0.08},
        "objects": [
            {
                "label": "basket",
                "track_id": 1,
                "pos_world": [0.0, 0.24, 0.50],
                "half_extents": [0.09, 0.08, 0.08],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": True,
            },
            {
                "label": "soup",
                "track_id": 2,
                "pos_world": [0.01, 0.25, 0.47],
                "half_extents": [0.03, 0.03, 0.045],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": False,
            },
            {
                "label": "plate",
                "track_id": 3,
                "pos_world": [0.15, 0.00, 0.435],
                "half_extents": [0.07, 0.07, 0.015],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": True,
            },
            {
                "label": "mug",
                "track_id": 4,
                "pos_world": [0.15, 0.00, 0.51],
                "half_extents": [0.04, 0.04, 0.06],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": True,
            },
            {
                "label": "pudding",
                "track_id": 5,
                "pos_world": [0.15, 0.13, 0.44],
                "half_extents": [0.04, 0.025, 0.02],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": False,
            },
        ],
        "clusters": [],
        "success": False,
    }
    rels = {r["subject"]: r for r in compute_containment_relations(world["objects"], table_z=0.42)}
    assert rels["soup"]["relation"] == "INSIDE" and rels["soup"]["target"] == "basket"
    assert rels["mug"]["relation"] == "ON" and rels["mug"]["target"] == "plate"
    assert rels["pudding"]["relation"] == "ON_TABLE" and "right_of plate" in rels["pudding"]["text"]

    snap = format_stateless_snapshot(world, goal=world["task"], recent_reports=["OK carry soup -> basket"])
    assert "CONTAINMENT" in snap
    assert "soup" in snap and "INSIDE basket" in snap
    assert "mug" in snap and "ON plate" in snap
    assert "GRIPPER: EMPTY / OPEN (80.0mm)" in snap

    # Closed gripper with empty jaws (<= 2mm, e.g. after push) must report EMPTY / CLOSED, NOT holding!
    closed_empty = enrich_world_state(
        {"telemetry": {"gripper_closed": True, "jaw_width_m": 0.0005}, "objects": []}
    )
    assert closed_empty["gripper_state"]["holding"] is False
    assert "EMPTY / CLOSED" in closed_empty["gripper_state"]["text"]
    closed_holding = enrich_world_state(
        {"telemetry": {"gripper_closed": True, "jaw_width_m": 0.032}, "objects": []}
    )
    assert closed_holding["gripper_state"]["holding"] is True


def test_so3_wrist_tilt_geometry_0_to_90_degrees() -> None:
    # At tilt=0, tool Z axis (3rd column) points straight down [0, 0, -1] for any yaw.
    r0 = build_ee_rot(yaw_rad=0.0, tilt_deg=0.0)
    r_yaw90 = build_ee_rot(yaw_rad=math.pi / 2.0, tilt_deg=0.0)
    assert np.allclose(r0[:, 2], [0.0, 0.0, -1.0], atol=1e-5)
    assert np.allclose(r_yaw90[:, 2], [0.0, 0.0, -1.0], atol=1e-5)

    # At tilt=90 toward +Y (tilt_dir=pi/2), tool Z axis points purely horizontally along +Y!
    r90 = build_ee_rot(yaw_rad=0.0, tilt_deg=90.0, tilt_dir_rad=math.pi / 2.0)
    assert np.allclose(r90[:, 2], [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(r90.T @ r90, np.eye(3), atol=1e-6)

    # Pure tilt SO(3) error from r0 -> r90 has exact geodesic magnitude pi/2 around -X.
    err = so3_rot_error(r90, r0)
    assert abs(float(np.linalg.norm(err)) - math.pi / 2.0) < 1e-4
    assert float(np.linalg.norm(so3_rot_error(r90, r90))) < 1e-6


def test_delayed_plan_reconciliation_strips_completed_and_guards_preemption() -> None:
    op1 = PlanOp("carry", {"label": "soup", "target_label": "basket"})
    op2 = PlanOp("carry", {"label": "sauce", "target_label": "basket"})
    op3 = PlanOp("push", {"label": "drawer", "target_xyz": [0.1, 0.2, 0.9]})

    # Snapshot at t_k saw none done; by t_apply, op1 completed and op2 is currently active.
    pending, preempt = reconcile_delayed_plan(
        [op1, op2, op3],
        completed_since_snapshot=[op1],
        active_op=op2,
        gripper_holding=False,
        preempt=True,
        active_elapsed_s=1.2,  # < 3.0s guard -> must NOT preempt!
        preempt_counts={},
    )
    assert not preempt
    assert [op.key for op in pending] == [op3.key]

    # If gripper is already holding an object, leading `pick` is dropped automatically.
    pending2, _ = reconcile_delayed_plan(
        [PlanOp("pick", {"label": "mug"}), PlanOp("place", {"xyz": [0.1, 0.0, 0.5]})],
        completed_since_snapshot=[],
        active_op=None,
        gripper_holding=True,
    )
    assert len(pending2) == 1 and pending2[0].skill == "place"

    # Guarded preemption succeeds once when elapsed >= 3.0s, then blocked on repeat.
    counts: dict[str, int] = {}
    _, p1 = reconcile_delayed_plan([op3], completed_since_snapshot=[], active_op=op2, gripper_holding=False, preempt=True, active_elapsed_s=3.5, preempt_counts=counts)
    _, p2 = reconcile_delayed_plan([op3], completed_since_snapshot=[], active_op=op2, gripper_holding=False, preempt=True, active_elapsed_s=5.0, preempt_counts=counts)
    assert p1 is True and p2 is False


class _MockAsyncAdapter(PlatformAdapter):
    """Deterministic mock adapter testing continuous async overlap + instant fault flush."""

    def __init__(self, *, fail_first_carry: bool = False) -> None:
        self._profile = RobotProfile("mock", 7, 0.0, (0, 0, 0), 0.08, (0, -1, 0), (1, 1, 1), ("cam",), "mock")
        self.fail_first_carry = fail_first_carry
        self.done_items: list[str] = []
        self.executed_skills: list[str] = []

    @property
    def profile(self) -> RobotProfile:
        return self._profile

    def reset(self) -> dict[str, Any]:
        return self.observe_world()

    def capture_rgbd(self, camera: str = "overhead_cam", width: int = 64, height: int = 64) -> RgbdFrame:
        raise NotImplementedError

    def observe_world(self) -> dict[str, Any]:
        return enrich_world_state(
            {
                "table_z": 0.0,
                "total_steps": len(self.executed_skills) * 10,
                "telemetry": {"ee_pos": [0.4, 0.0, 0.3], "gripper_closed": False},
                "objects": [],
                "clusters": [],
                "success": self.check_success(),
            }
        )

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.05)
        lbl = str(args.get("label", ""))
        self.executed_skills.append(f"{name}:{lbl}")
        if self.fail_first_carry and name == "carry" and lbl == "a":
            self.fail_first_carry = False
            return {"ok": False, "fault": {"kind": "ForceLimitExceeded"}}
        if name == "carry":
            self.done_items.append(lbl)
        return {"ok": True, "steps": 10, "success": self.check_success()}

    def check_success(self) -> bool:
        return {"a", "b"}.issubset(set(self.done_items))

    def close(self) -> None:
        return None


def test_event_driven_async_orchestrator_flushes_queue_on_fault_and_recovers() -> None:
    adapter = _MockAsyncAdapter(fail_first_carry=True)
    calls = {"n": 0}

    def planner(prompt: str, _world: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        time.sleep(0.04)
        if "FAULT carry|a|" in prompt:
            # Recovery plan after event-driven safety interrupt!
            return {
                "plan": [
                    {"skill": "push", "args": {"label": "blocker", "target_xyz": [0.3, 0.3, 0.0]}},
                    {"skill": "carry", "args": {"label": "a", "target_label": "bin"}},
                    {"skill": "carry", "args": {"label": "b", "target_label": "bin"}},
                ],
                "done": False,
            }
        if calls["n"] == 1:
            return {
                "plan": [
                    {"skill": "carry", "args": {"label": "a", "target_label": "bin"}},
                    {"skill": "carry", "args": {"label": "b", "target_label": "bin"}},
                ],
                "done": False,
            }
        return {"plan": [], "done": False}

    orch = EventDrivenAsyncOrchestrator(adapter, planner, goal="put a and b in bin", mode="async", pose_tolerance_m=0.01)
    res = orch.run()
    assert res["success"] is True, res
    assert res["fault_interrupts"] == 1
    # Proves `carry:b` was flushed immediately when `carry:a` faulted instead of running blindly!
    assert adapter.executed_skills[0] == "carry:a"
    assert adapter.executed_skills[1] == "push:blocker"
    assert adapter.executed_skills[2:] == ["carry:a", "carry:b"]


def test_rgb_visual_sig_separates_identical_size_different_color() -> None:
    he = [0.032, 0.032, 0.046]
    red_a = visual_signature([0.4, -0.2, 0.05], he, [0.88, 0.16, 0.14])
    red_shifted_light = visual_signature([0.4, 0.25, 0.05], he, [0.84, 0.18, 0.16])
    blue_same_size = visual_signature([0.4, -0.2, 0.05], he, [0.14, 0.25, 0.86])

    d_same = float(np.linalg.norm(red_a - red_shifted_light))
    d_diff = float(np.linalg.norm(red_a - blue_same_size))
    assert d_same < 0.015, f"same red object under lighting drift drifted too far: {d_same}"
    assert d_diff > 0.10, f"identical-size red vs blue must separate clearly: {d_diff}"


def test_gymnasium_bridge_maps_gym_import_without_legacy_package() -> None:
    import sys

    from agent.platforms.libero_adapter import _bridge_gymnasium_for_libero

    prev = sys.modules.pop("gym", None)
    try:
        _bridge_gymnasium_for_libero()
        import gym  # type: ignore[import-not-found]

        assert gym.__name__ == "gymnasium"
    finally:
        if prev is not None:
            sys.modules["gym"] = prev
        else:
            sys.modules.pop("gym", None)


def test_agy_provider_factory_and_strict_json_extraction(tmp_path: Path) -> None:
    import base64
    import json
    import stat
    import sys

    import pytest

    from agent.agy_provider import AntigravityCliProvider, extract_json_object
    from agent.providers import create_provider

    assert extract_json_object('{"done": false, "plan": []}') == {"done": False, "plan": []}
    assert extract_json_object('```json\n{"tags": [], "done": true}\n```') == {"tags": [], "done": True}
    with pytest.raises(ValueError):
        extract_json_object("[1, 2, 3]")
    with pytest.raises(ValueError):
        extract_json_object("not json")

    prov = create_provider("agy", model="gemini-4-neon-low")
    assert prov.name == "agy:gemini-4-neon-low"
    prov.close()

    # Exercise live subprocess spawn, lock safety, multi-turn stream-json, and reset_session().
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "turn = 0\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    turn += 1\n"
        "    evt = {'event': 'result', 'result': {'status': 'SUCCESS', "
        "'response': json.dumps({'turn': turn, 'plan': [], 'done': False}), "
        "'usage': {'input_tokens': 10, 'output_tokens': 5, 'thinking_tokens': 2, 'total_tokens': 17}}}\n"
        "    print(json.dumps(evt), flush=True)\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IXUSR)
    p2 = AntigravityCliProvider(model="test-neon", agy_bin=str(fake_agy))
    try:
        png_stub = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        r1 = p2.decide_tool_call("sys", {"k": 1}, "goal", images_b64=[("cam", png_stub)])
        r2 = p2.decide_tool_call("sys", {"k": 2}, "goal", images_b64=[("cam", png_stub)])
        assert r1["turn"] == 1 and r2["turn"] == 2
        assert p2.last_usage == {"input_tokens": 10, "output_tokens": 7, "total_tokens": 17}
        p2.reset_session()
        r3 = p2.decide_tool_call("sys", {"k": 3}, "goal")
        # Keeps the warm `agy` process alive across episodes (turn 3 instead of cold-rebooting).
        assert r3["turn"] == 3
    finally:
        p2.close()


class _LedgerAdapter(_MockAsyncAdapter):
    """Tracked objects move when carried; the benchmark oracle never fires, so only the harness ledger can end."""

    BIN = {"label": "bin", "pos_world": [0.5, 0.0, 0.04], "half_extents": [0.1, 0.1, 0.04], "is_container": True}

    def __init__(self) -> None:
        super().__init__()
        self.objects = {
            "bin": dict(self.BIN),
            "a": {"label": "a", "pos_world": [0.3, 0.2, 0.02], "half_extents": [0.02, 0.02, 0.02]},
            "b": {"label": "b", "pos_world": [0.3, -0.2, 0.02], "half_extents": [0.02, 0.02, 0.02]},
        }
        self.clusters = [{"cluster_id": 7, "centroid": [0.2, -0.3, 0.02], "half_extents": [0.02, 0.02, 0.02]}]

    def observe_world(self) -> dict[str, Any]:
        return enrich_world_state(
            {
                "table_z": 0.0,
                "total_steps": len(self.executed_skills) * 10,
                "telemetry": {"ee_pos": [0.4, 0.0, 0.3], "gripper_closed": False},
                "objects": [dict(o) for o in self.objects.values()],
                "clusters": [dict(c) for c in self.clusters],
                "success": False,
            }
        )

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        lbl = str(args.get("label", ""))
        if name == "tag_object":
            self.executed_skills.append(f"tag:{lbl}")
            return {"ok": True}
        self.executed_skills.append(f"{name}:{lbl}")
        if name == "carry" and lbl in self.objects:
            self.objects[lbl]["pos_world"] = [0.5, 0.0, 0.03]
        return {"ok": True, "steps": 10}

    def check_success(self) -> bool:
        return False


def test_goal_ledger_verifies_support_and_side_relations_from_geometry() -> None:
    world = _LedgerAdapter().observe_world()
    world["objects"][1]["pos_world"] = [0.5, 0.0, 0.03]  # a now rests inside the bin
    ledger = evaluate_goal_ledger(
        [
            {"subject": "a", "relation": "INSIDE", "target": "bin"},
            {"subject": "b", "relation": "ON", "target": "bin"},
            {"subject": "b", "relation": "right_of", "target": "a"},
            {"subject": "c", "relation": "INSIDE", "target": "bin"},
            {"subject": "stove", "relation": "STATE", "target": "on"},
        ],
        enrich_world_state(world),
    )
    assert [e["status"] for e in ledger] == ["met", "unmet", "unmet", "unmet", "unverifiable"], ledger
    assert "not tracked" in ledger[3]["evidence"]


def _ledger_planner(script: list[dict[str, Any]]) -> Any:
    calls = {"n": 0, "prompts": []}

    def planner(prompt: str, _world: dict[str, Any]) -> dict[str, Any]:
        calls["prompts"].append(prompt)
        reply = script[min(calls["n"], len(script) - 1)]
        calls["n"] += 1
        return reply

    return planner, calls


def test_harness_refuses_premature_done_until_every_goal_relation_is_verified() -> None:
    adapter = _LedgerAdapter()
    goal = [{"subject": "a", "relation": "INSIDE", "target": "bin"}, {"subject": "b", "relation": "INSIDE", "target": "bin"}]
    planner, calls = _ledger_planner(
        [
            {"goal": goal, "plan": [{"skill": "carry", "args": {"label": "a", "target_label": "bin"}}], "done": False},
            {"plan": [], "done": True},  # premature: b is still on the table
            {"plan": [{"skill": "carry", "args": {"label": "b", "target_label": "bin"}}], "done": False},
            {"plan": [], "done": True},
        ]
    )
    res = EventDrivenAsyncOrchestrator(adapter, planner, goal="put a and b in the bin", mode="sync", pose_tolerance_m=0.01).run()
    assert adapter.executed_skills == ["carry:a", "carry:b"], adapter.executed_skills
    assert any(r.startswith("DONE_REFUSED") and "b INSIDE bin" in r for r in res["reports"]), res["reports"]
    assert res["goal_verified"] is True
    assert "GOAL LEDGER" in calls["prompts"][1] and "[x] a INSIDE bin" in calls["prompts"][1]
    assert "BUDGET:" in calls["prompts"][1]


def test_harness_skips_ops_that_would_move_an_already_verified_object() -> None:
    adapter = _LedgerAdapter()
    goal = [{"subject": "a", "relation": "INSIDE", "target": "bin"}, {"subject": "b", "relation": "INSIDE", "target": "bin"}]
    redo = [
        {"skill": "carry", "args": {"label": "a", "target_label": "bin"}},
        {"skill": "carry", "args": {"label": "b", "target_label": "bin"}},
    ]
    planner, _ = _ledger_planner(
        [
            {"goal": goal, "plan": redo[:1], "done": False},
            {"plan": redo, "done": False},  # re-plans a, already verified inside
            {"plan": [], "done": True},
        ]
    )
    res = EventDrivenAsyncOrchestrator(adapter, planner, goal="put a and b in the bin", mode="sync", pose_tolerance_m=0.01).run()
    assert adapter.executed_skills == ["carry:a", "carry:b"], adapter.executed_skills
    assert any(r.startswith("SKIPPED carry|a|bin") for r in res["reports"]), res["reports"]


def test_harness_refuses_relabelling_a_finished_object_but_allows_corrections() -> None:
    adapter = _LedgerAdapter()
    goal = [{"subject": "a", "relation": "INSIDE", "target": "bin"}]
    retag = {"tags": [{"cluster_id": 7, "label": "a"}], "plan": [], "done": False}
    # While a's goal is unmet, re-pointing its label is a tracker correction and goes through.
    planner, _ = _ledger_planner([{"goal": goal, "plan": [], "done": False}, retag, {"plan": [], "done": True}])
    EventDrivenAsyncOrchestrator(adapter, planner, goal="put a in the bin", mode="sync", pose_tolerance_m=0.01).run()
    assert "tag:a" in adapter.executed_skills
    # Once a is verified inside the bin, relabelling another object as `a` is refused.
    adapter = _LedgerAdapter()
    planner, _ = _ledger_planner(
        [
            {"goal": goal, "plan": [{"skill": "carry", "args": {"label": "a", "target_label": "bin"}}], "done": False},
            retag,
            {"plan": [], "done": True},
        ]
    )
    res = EventDrivenAsyncOrchestrator(adapter, planner, goal="put a in the bin", mode="sync", pose_tolerance_m=0.01).run()
    assert "tag:a" not in adapter.executed_skills
    assert any(r.startswith("TAG_REFUSED a") for r in res["reports"]), res["reports"]
