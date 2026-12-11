"""Versioned world-state plan stamps and stale-plan invalidation in the async orchestrator."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from agent.async_orchestrator import EventDrivenAsyncOrchestrator, PlanOp
from agent.plan_versioning import PlanStamp, find_stale_references, snapshot_object_states
from agent.platforms.base import PlatformAdapter, RgbdFrame, RobotProfile
from agent.scene_predicates import enrich_world_state

TOL_M = 0.01
BIN_POS = [0.5, 0.0, 0.05]


def _obj(label: str, pos: list[float], **extra: Any) -> dict[str, Any]:
    return {"label": label, "pos_world": list(pos), "half_extents": [0.02, 0.02, 0.02], **extra}


def _world(objects: list[dict[str, Any]], **telemetry: Any) -> dict[str, Any]:
    return enrich_world_state({"table_z": 0.0, "telemetry": dict(telemetry), "objects": objects, "clusters": []})


def _bin() -> dict[str, Any]:
    return {"label": "bin", "pos_world": list(BIN_POS), "half_extents": [0.10, 0.10, 0.05], "is_container": True}


def test_plan_stamp_detects_motion_held_and_containment_changes() -> None:
    w0 = _world([_obj("a", [0.3, 0.0, 0.02]), _obj("b", [0.3, 0.1, 0.02]), _bin()])
    stamp = PlanStamp(1, snapshot_object_states(w0, {"a", "b", "bin", "ghost"}))
    assert set(stamp.objects) == {"a", "b", "bin"}  # untracked labels are not stamped
    assert stamp.objects["a"].held is False and stamp.objects["a"].container is None

    # Sub-tolerance jitter is not staleness.
    w_jitter = _world([_obj("a", [0.305, 0.0, 0.02]), _obj("b", [0.3, 0.1, 0.02]), _bin()])
    assert find_stale_references(stamp, w_jitter, {"a", "b", "bin"}, pose_tolerance_m=TOL_M) == []

    # a moved 4 cm, b now held by the gripper, bin disappeared from tracking.
    w_changed = _world(
        [_obj("a", [0.34, 0.0, 0.02]), _obj("b", [0.3, 0.1, 0.02], visibility="HeldByGripper")],
        gripper_closed=True,
        jaw_width_m=0.03,
    )
    reasons = find_stale_references(stamp, w_changed, {"a", "b", "bin"}, pose_tolerance_m=TOL_M)
    assert any(r.startswith("a: moved 40.0 mm") for r in reasons)
    assert "b: held False -> True" in reasons
    assert "bin: no longer tracked" in reasons

    # a dropped inside the bin: containment change is reported even when checked alone.
    w_inside = _world([_obj("a", [0.3, 0.0, 0.02]), _bin()])
    w_inside["containment"] = [{"subject": "a", "relation": "INSIDE", "target": "bin"}]
    assert find_stale_references(stamp, w_inside, {"a"}, pose_tolerance_m=TOL_M) == ["a: container None -> bin"]

    # Rebaselining after our own op absorbs the expected change.
    rebased = stamp.rebaselined({"a"}, w_changed)
    assert find_stale_references(rebased, w_changed, {"a"}, pose_tolerance_m=TOL_M) == []

    with pytest.raises(ValueError):
        find_stale_references(stamp, w0, {"a"}, pose_tolerance_m=0.0)


class _DisturbedTableAdapter(PlatformAdapter):
    """Three items carried into a bin; carrying `a` knocks `c` 5 cm sideways (external change)."""

    def __init__(self) -> None:
        self._profile = RobotProfile("mock", 7, 0.0, (0, 0, 0), 0.08, (0, -1, 0), (1, 1, 1), ("cam",), "mock")
        self._lock = threading.Lock()
        self.positions = {"a": [0.3, -0.1, 0.02], "b": [0.3, 0.0, 0.02], "c": [0.3, 0.1, 0.02]}
        self.inside: set[str] = set()
        self.executed: list[str] = []

    @property
    def profile(self) -> RobotProfile:
        return self._profile

    def reset(self) -> dict[str, Any]:
        return self.observe_world()

    def capture_rgbd(self, camera: str = "overhead_cam", width: int = 64, height: int = 64) -> RgbdFrame:
        raise NotImplementedError

    def observe_world(self) -> dict[str, Any]:
        with self._lock:
            objs = [_obj(k, v) for k, v in self.positions.items()]
        return {"table_z": 0.0, "telemetry": {"gripper_closed": False}, "objects": [*objs, _bin()], "clusters": [], "success": self.check_success()}

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.05)
        lbl = str(args.get("label", ""))
        with self._lock:
            self.executed.append(f"{name}:{lbl}")
            if name == "carry" and lbl in self.positions:
                self.positions[lbl] = [BIN_POS[0], BIN_POS[1], 0.03]
                self.inside.add(lbl)
                if lbl == "a":
                    self.positions["c"][1] += 0.05
        return {"ok": True, "steps": 10}

    def check_success(self) -> bool:
        return {"a", "b", "c"} <= self.inside

    def close(self) -> None:
        return None


def _planner_from_snapshot(_prompt: str, world: dict[str, Any]) -> dict[str, Any]:
    time.sleep(0.04)
    inside = {r["subject"] for r in world.get("containment", []) if r.get("relation") == "INSIDE"}
    todo = [lbl for lbl in ("a", "b", "c") if lbl not in inside]
    return {"plan": [{"skill": "carry", "args": {"label": lbl, "target_label": "bin"}} for lbl in todo], "done": not todo}


def test_async_orchestrator_discards_stale_plan_when_referenced_object_moves() -> None:
    adapter = _DisturbedTableAdapter()
    orch = EventDrivenAsyncOrchestrator(
        adapter, _planner_from_snapshot, goal="put a, b, c in bin", mode="async", pose_tolerance_m=TOL_M
    )
    res = orch.run()
    assert res["success"] is True, res
    assert res["stale_plan_invalidations"] >= 1, res
    stale = [r for r in res["reports"] if r.startswith("STALE_PLAN")]
    assert stale and "c: moved 50.0 mm" in stale[0], res["reports"]
    # Our own carry of `a` into the bin must never be reported as staleness.
    assert not any("a:" in r for r in stale)
    assert adapter.executed[0] == "carry:a"
    assert sorted(adapter.executed) == ["carry:a", "carry:b", "carry:c"]


def test_orchestrator_requires_explicit_pose_tolerance() -> None:
    adapter = _DisturbedTableAdapter()
    with pytest.raises(TypeError):
        EventDrivenAsyncOrchestrator(adapter, _planner_from_snapshot, "goal")  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        EventDrivenAsyncOrchestrator(adapter, _planner_from_snapshot, "goal", pose_tolerance_m=-1.0)
    assert PlanOp("stack", {"top_label": "p2", "base_label": "p1"}).referenced_labels == frozenset({"p1", "p2"})
