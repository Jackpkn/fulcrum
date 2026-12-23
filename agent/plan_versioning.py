"""World-state stamps for delayed / asynchronous plans.

A plan produced from a world snapshot is only valid while the objects it references are where
the planner saw them. `PlanStamp` records, per referenced object, its tracked position plus its
held / containment state at plan time. Before each step the orchestrator compares the stamp with
the live world; any referenced object that moved beyond the tracking tolerance, changed
held/containment state, or lost tracking invalidates the remainder of the plan.

Expected changes caused by the orchestrator's own completed operations are folded back into the
stamp (`rebaselined`) so a plan is never invalidated by its own progress.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Iterable, Mapping

from agent.scene_predicates import enrich_world_state, pose_known

# PlanOp argument keys that name tracked objects (sources, handles, destinations, stack parts).
OBJECT_REFERENCE_ARG_KEYS = (
    "label",
    "source_label",
    "handle_label",
    "target_label",
    "receptacle_label",
    "top_label",
    "base_label",
)
_CONTAINMENT_RELATIONS = ("INSIDE", "ON")


@dataclass(frozen=True)
class ObjectStamp:
    label: str
    pos_world: tuple[float, float, float]
    held: bool
    container: str | None


@dataclass(frozen=True)
class PlanStamp:
    """Per-object world state that a plan version was computed against."""

    version: int
    objects: Mapping[str, ObjectStamp]

    def rebaselined(self, labels: Iterable[str], world: dict[str, Any]) -> PlanStamp:
        """Refresh measured progress. Preserve lost tracks to invalidate stale actions."""
        live = snapshot_object_states(world, labels)
        merged = dict(self.objects)
        merged.update(live)
        return replace(self, objects=merged)

    def adopt_untracked(self, labels: Iterable[str], world: dict[str, Any]) -> PlanStamp:
        """Stamp referenced labels that first became tracked after the plan was made."""
        missing = [lbl for lbl in labels if lbl not in self.objects]
        if not missing:
            return self
        merged = dict(self.objects)
        merged.update(snapshot_object_states(world, missing))
        return replace(self, objects=merged)


def referenced_labels_of_args(args: Mapping[str, Any]) -> frozenset[str]:
    labels = set()
    for key in OBJECT_REFERENCE_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            labels.add(val.strip())
    return frozenset(labels)


def _ensure_enriched(world: dict[str, Any]) -> dict[str, Any]:
    if "containment" in world and "gripper_state" in world:
        return world
    return enrich_world_state(world)


def snapshot_object_states(world: dict[str, Any], labels: Iterable[str]) -> dict[str, ObjectStamp]:
    """Capture pose + held + containment for each label currently tracked in `world`."""
    ew = _ensure_enriched(world)
    wanted = set(labels)
    held_label = (ew.get("gripper_state") or {}).get("held_label")
    containers = {
        str(rel["subject"]): str(rel["target"])
        for rel in ew.get("containment") or []
        if rel.get("relation") in _CONTAINMENT_RELATIONS
    }
    out: dict[str, ObjectStamp] = {}
    for obj in ew.get("objects") or []:
        label = str(obj.get("label", "")).strip()
        pos = obj.get("pos_world")
        if not (pose_known(obj) or obj.get("visibility") == "HeldByGripper") or label not in wanted or pos is None or len(pos) < 3:
            continue
        if not all(math.isfinite(float(v)) for v in pos[:3]):
            continue
        out[label] = ObjectStamp(
            label=label,
            pos_world=(float(pos[0]), float(pos[1]), float(pos[2])),
            held=obj.get("visibility") == "HeldByGripper" or held_label == label,
            container=containers.get(label),
        )
    return out


def find_stale_references(
    stamp: PlanStamp,
    live_world: dict[str, Any],
    labels: Iterable[str],
    *,
    pose_tolerance_m: float,
) -> list[str]:
    """Explain every way the live world diverged from `stamp` for the referenced `labels`."""
    tol = validate_pose_tolerance(pose_tolerance_m)
    wanted = [lbl for lbl in sorted(set(labels)) if lbl in stamp.objects]
    live = snapshot_object_states(live_world, wanted)
    reasons: list[str] = []
    for label in wanted:
        then = stamp.objects[label]
        now = live.get(label)
        if now is None:
            reasons.append(f"{label}: no longer tracked")
            continue
        moved = math.dist(then.pos_world, now.pos_world)
        if moved > tol:
            reasons.append(f"{label}: moved {moved * 1000.0:.1f} mm > tolerance {tol * 1000.0:.1f} mm")
        if then.held != now.held:
            reasons.append(f"{label}: held {then.held} -> {now.held}")
        if then.container != now.container:
            reasons.append(f"{label}: container {then.container} -> {now.container}")
    return reasons


def validate_pose_tolerance(pose_tolerance_m: float) -> float:
    tol = float(pose_tolerance_m)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"pose_tolerance_m must be a positive finite distance, got {pose_tolerance_m!r}")
    return tol
