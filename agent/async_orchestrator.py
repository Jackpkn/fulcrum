"""Event-Driven Speculative Async Orchestrator (Fulcrum + ARP-Agent synthesis).

Runs multi-step skill plans continuously with ZERO pause while a stateless VLM planner
revises the remaining plan in parallel, reconciles delayed revisions against intervening
completions and gripper state, AND immediately flushes pending ops + wakes the planner on
any 1 kHz physical safety fault (avoiding blind-async long-horizon failure cascades).

Every reconciled plan is versioned and stamped with the pose + held/containment state of the
objects it references (`agent.plan_versioning`). Before each step the stamp is compared with the
live world; if a referenced object drifted beyond `pose_tolerance_m` (the perception tracking
tolerance, an explicit constructor argument because no tracking sigma is exposed through
`observe_world` / the SHM client), changed held/containment state, or lost tracking, the stale
remainder is discarded with a logged reason and a replan is requested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import threading
import time
from typing import Any, Callable

from agent.plan_versioning import (
    PlanStamp,
    find_stale_references,
    referenced_labels_of_args,
    snapshot_object_states,
    validate_pose_tolerance,
)
from agent.platforms.base import PlatformAdapter
from agent.scene_predicates import enrich_world_state, evaluate_goal_ledger, format_stateless_snapshot

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlanOp:
    skill: str
    args: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Canonical identity key for delayed-plan prefix reconciliation."""
        lbl = str(
            self.args.get("label")
            or self.args.get("source_label")
            or self.args.get("handle_label")
            or ""
        ).strip().lower()
        dst = str(
            self.args.get("target_label")
            or self.args.get("receptacle_label")
            or ""
        ).strip().lower()
        if not dst and self.args.get("target_xyz") is not None:
            xyz = [round(float(v), 2) for v in self.args["target_xyz"]]
            dst = f"xyz:{xyz}"
        elif not dst and self.args.get("xyz") is not None:
            xyz = [round(float(v), 2) for v in self.args["xyz"]]
            dst = f"xyz:{xyz}"
        rel = str(self.args.get("relation") or "").strip().lower()
        if rel:
            dst = f"{rel}:{dst}"
        return f"{self.skill.lower()}|{lbl}|{dst}"

    @property
    def referenced_labels(self) -> frozenset[str]:
        """Tracked-object labels this operation depends on (sources, handles, destinations)."""
        return referenced_labels_of_args(self.args)

    def to_dict(self) -> dict[str, Any]:
        return {"skill": self.skill, "args": dict(self.args)}

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> PlanOp:
        skill = str(raw.get("skill") or raw.get("do") or "")
        args = dict(raw.get("args") or {})
        # Support flat ARP-style op dicts ({do: "carry", obj: ..., dest: ...}) cleanly.
        if "obj" in raw and "label" not in args:
            args["label"] = raw["obj"]
        if "dest" in raw and "target_label" not in args:
            args["target_label"] = raw["dest"]
        return PlanOp(skill=skill, args=args)


def reconcile_delayed_plan(
    incoming: list[PlanOp],
    *,
    completed_since_snapshot: list[PlanOp],
    active_op: PlanOp | None,
    gripper_holding: bool,
    preempt: bool = False,
    active_elapsed_s: float = 0.0,
    preempt_counts: dict[str, int] | None = None,
) -> tuple[list[PlanOp], bool]:
    """Reconcile a delayed VLM plan (computed at `t_k`) against progress up to `t_apply`.

    1. Drops the prefix through the latest operation already completed since `t_k`.
    2. Drops leading ops matching the currently executing `active_op` (unless preempted).
    3. Drops leading ops physically incompatible with current gripper state (`pick` while
       holding, or bare `place` while empty).
    4. Guards preemption (`elapsed >= 3.0s` and at most once per op key) to stop thrashing.
    """
    ops = list(incoming)
    completed_keys = {op.key for op in completed_since_snapshot}

    # 1. Drop prefix through the latest operation completed since the snapshot was taken.
    last_done_idx = -1
    for idx, op in enumerate(ops):
        if op.key in completed_keys:
            last_done_idx = idx
    if last_done_idx >= 0:
        ops = ops[last_done_idx + 1 :]

    # 2. Decide guarded preemption on active_op.
    counts = preempt_counts if preempt_counts is not None else {}
    should_preempt = False
    if active_op is not None:
        if preempt and active_elapsed_s >= 3.0 and counts.get(active_op.key, 0) < 1:
            should_preempt = True
            counts[active_op.key] = counts.get(active_op.key, 0) + 1
        elif ops and ops[0].key == active_op.key:
            ops = ops[1:]

    # 3. Drop leading ops incompatible with live physical gripper occupancy.
    while ops:
        head = ops[0].skill.lower()
        if gripper_holding and head in ("pick", "carry", "insert"):
            ops.pop(0)
        elif (not gripper_holding) and head == "place":
            ops.pop(0)
        else:
            break

    return ops, should_preempt


def labels_referenced_by(ops: list[PlanOp]) -> frozenset[str]:
    labels: set[str] = set()
    for op in ops:
        labels |= op.referenced_labels
    return frozenset(labels)


PlannerFn = Callable[[str, dict[str, Any]], dict[str, Any]]

# Skills that move their `label` object; running one on an object whose goal is verified undoes progress.
MOVING_SKILLS = frozenset({"pick", "carry", "insert", "place", "push"})
# A planner that keeps insisting on `done` against unmet goals is overruled at most this often, then believed
# (perception can miss a relation; the episode must still end).
MAX_DONE_REFUSALS = 2


def _boxes_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Axis-aligned overlap of two measured boxes (`pos_world`/`centroid` + `half_extents`)."""
    pa = a.get("pos_world") if a.get("pos_world") is not None else a.get("centroid")
    pb = b.get("pos_world") if b.get("pos_world") is not None else b.get("centroid")
    if pa is None or pb is None:
        return True  # cannot tell: do not block
    return all(
        abs(float(pa[i]) - float(pb[i])) <= float(a["half_extents"][i]) + float(b["half_extents"][i]) for i in range(3)
    )


class EventDrivenAsyncOrchestrator:
    """Overlaps stateless VLM planning with continuous skill execution + 1 ms fault interrupts."""

    def __init__(
        self,
        adapter: PlatformAdapter,
        planner_fn: PlannerFn,
        goal: str,
        *,
        mode: str = "async",
        max_planner_calls: int = 12,
        max_ops: int = 20,
        max_wall_s: float = 120.0,
        snapshot_enricher: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        pose_tolerance_m: float | None = None,
        budget_note: Callable[[], str] | None = None,
    ) -> None:
        if mode not in ("async", "sync"):
            raise ValueError(f"mode must be 'async' or 'sync', got {mode!r}")
        if pose_tolerance_m is None:
            pose_tolerance_m = 0.5 * float(adapter.profile.gripper_max_width_m)
        self._pose_tolerance_m = validate_pose_tolerance(pose_tolerance_m)
        self._adapter = adapter
        self._planner_fn = planner_fn
        self._goal = goal
        self._mode = mode
        self._max_planner_calls = max_planner_calls
        self._max_ops = max_ops
        self._max_wall_s = float(max_wall_s)
        self._snapshot_enricher = snapshot_enricher

        self._lock = threading.Lock()
        self._wake_planner = threading.Event()
        self._stop = threading.Event()
        self._pending: list[PlanOp] = []
        self._pending_stamp: PlanStamp | None = None
        self._plan_version = 0
        self._stale_invalidations = 0
        self._pending_tags: list[dict[str, Any]] = []
        self._completed: list[PlanOp] = []
        self._reports: list[str] = []
        self._active_op: PlanOp | None = None
        self._active_started_t = 0.0
        self._preempt_counts: dict[str, int] = {}
        self._planner_done = False
        self._latest_world: dict[str, Any] = {}
        self._planner_calls = 0
        self._reconciled_plans = 0
        self._fault_interrupts = 0
        self._budget_note = budget_note
        self._t0 = time.monotonic()
        self._ops_executed = 0
        self._goal_items: list[dict[str, str]] = []
        self._done_refusals = 0
        self._faulted_labels: set[str] = set()

    def _tag_conflict(self, item: dict[str, Any]) -> str | None:
        """Re-pointing a label at a different physical object is refused only for a finished object (all
        of its goal relations verified): that is relabel-and-rehandle. While its goal is unmet, or after its
        op faulted, a re-tag is the planner correcting the tracker and is allowed."""
        label = str(item.get("label", ""))
        if item.get("cluster_id") is None or label in self._faulted_labels:
            return None
        mine = [e for g, e in zip(self._goal_items, self._ledger(self._latest_world)) if g["subject"] == label]
        if not mine or any(e["status"] != "met" for e in mine):
            return None
        tracked = next((o for o in self._latest_world.get("objects", []) if str(o.get("label")) == label), None)
        cluster = next(
            (c for c in self._latest_world.get("clusters", []) if c.get("cluster_id") == item["cluster_id"]), None
        )
        if tracked is None or cluster is None or _boxes_overlap(tracked, cluster):
            return None
        where = [round(float(v), 3) for v in tracked["pos_world"][:3]]
        return f"its goal is verified and it tracks a different object at {where}"

    def _apply_tags(self, tags: list[dict[str, Any]]) -> None:
        for item in tags:
            conflict = self._tag_conflict(item)
            if conflict is not None:
                self._reports.append(f"TAG_REFUSED {item.get('label')} <- cluster [{item.get('cluster_id')}]: {conflict}")
                continue
            res = self._adapter.execute_skill("tag_object", item)
            if res.get("ok"):
                src = f"box {item['box_uv']}" if item.get("box_uv") is not None else f"cluster [{item.get('cluster_id')}]"
                self._reports.append(f"tagged {item.get('label')} <- {src}")

    def _capture_world_main_thread(self) -> dict[str, Any]:
        w = enrich_world_state(self._adapter.observe_world())
        if self._snapshot_enricher is not None:
            w = self._snapshot_enricher(w)
        return w

    def _flush_pending_tags_main_thread(self) -> None:
        with self._lock:
            tags = list(self._pending_tags)
            self._pending_tags.clear()
        if tags:
            self._apply_tags(tags)

    def _merge_goal_locked(self, raw: Any) -> None:
        """Goal relations only accumulate: a later reply cannot shrink the goal to make `done` pass."""
        have = {(g["subject"], g["relation"], g["target"]) for g in self._goal_items}
        for g in raw if isinstance(raw, list) else []:
            key = (str(g.get("subject", "")), str(g.get("relation", "")), str(g.get("target", "")))
            if all(key) and key not in have:
                have.add(key)
                self._goal_items.append(dict(zip(("subject", "relation", "target"), key)))

    def _ledger(self, world: dict[str, Any]) -> list[dict[str, Any]]:
        return evaluate_goal_ledger(self._goal_items, world) if self._goal_items and world else []

    def _budget_text_locked(self) -> str:
        parts = [
            f"planner_calls_left={self._max_planner_calls - self._planner_calls}",
            f"ops_left={self._max_ops - self._ops_executed}",
            f"wall_s_left={max(0.0, self._max_wall_s - (time.monotonic() - self._t0)):.0f}",
        ]
        if self._budget_note is not None:
            parts.append(self._budget_note())
        return " ".join(parts)

    def _verified_subject_locked(self, op: PlanOp) -> str | None:
        """The op would move an object whose every goal relation is already verified: return why."""
        label = str(op.args.get("label") or op.args.get("source_label") or "")
        if op.skill.lower() not in MOVING_SKILLS or not label:
            return None
        mine = [e for g, e in zip(self._goal_items, self._ledger(self._latest_world)) if g["subject"] == label]
        if mine and all(e["status"] == "met" for e in mine):
            return "; ".join(e["evidence"] for e in mine)
        return None

    def _accept_done_locked(self, world: dict[str, Any]) -> bool:
        unmet = [e for e in self._ledger(world) if e["status"] == "unmet"]
        if not unmet or self._done_refusals >= MAX_DONE_REFUSALS:
            return True
        self._done_refusals += 1
        detail = "; ".join(f"{e['text']} ({e['evidence']})" for e in unmet)
        self._reports.append(f"DONE_REFUSED ({self._done_refusals}/{MAX_DONE_REFUSALS}): unmet {detail}")
        return False

    def _invoke_planner(self, snapshot_world: dict[str, Any], completed_count_at_snap: int) -> None:
        with self._lock:
            active_dict = self._active_op.to_dict() if self._active_op else None
            queued_dicts = [op.to_dict() for op in self._pending]
            reports_copy = list(self._reports)
            ledger = self._ledger(snapshot_world)
            budget = self._budget_text_locked()
        prompt = format_stateless_snapshot(
            snapshot_world,
            goal=self._goal,
            active_op=active_dict,
            queued_ops=queued_dicts,
            recent_reports=reports_copy,
            goal_ledger=ledger,
            budget=budget,
        )
        reply = self._planner_fn(prompt, snapshot_world)
        with self._lock:
            self._planner_calls += 1
            self._merge_goal_locked(reply.get("goal"))
            if reply.get("tags"):
                self._pending_tags.extend(list(reply["tags"]))
            incoming = [PlanOp.from_dict(x) for x in (reply.get("plan") or []) if x.get("skill") or x.get("do")]
            completed_since = self._completed[completed_count_at_snap:]
            ew = enrich_world_state(self._latest_world or snapshot_world)
            holding = bool(ew["gripper_state"]["holding"])
            elapsed = (time.monotonic() - self._active_started_t) if self._active_op else 0.0
            new_pending, _ = reconcile_delayed_plan(
                incoming,
                completed_since_snapshot=completed_since,
                active_op=self._active_op,
                gripper_holding=holding,
                preempt=bool(reply.get("preempt", False)),
                active_elapsed_s=elapsed,
                preempt_counts=self._preempt_counts,
            )
            self._pending = new_pending
            self._pending_stamp = self._stamp_plan_locked(new_pending, snapshot_world, completed_since)
            self._reconciled_plans += 1
            if bool(reply.get("done", False)) and not holding and not self._pending:
                self._planner_done = self._accept_done_locked(self._latest_world or snapshot_world)

    def _stamp_plan_locked(
        self, ops: list[PlanOp], snapshot_world: dict[str, Any], completed_since: list[PlanOp]
    ) -> PlanStamp:
        """Version the plan against the world the planner saw, folding in our own progress since."""
        self._plan_version += 1
        labels = labels_referenced_by(ops)
        stamp = PlanStamp(self._plan_version, snapshot_object_states(snapshot_world, labels))
        own_progress = labels_referenced_by(completed_since + ([self._active_op] if self._active_op else []))
        if own_progress and self._latest_world:
            stamp = stamp.rebaselined(own_progress & labels, self._latest_world)
        return stamp

    def _discard_if_stale_locked(self, next_op: PlanOp) -> bool:
        """Compare the pending plan's stamp with the live world before executing `next_op`."""
        stamp = self._pending_stamp
        if stamp is None or not self._latest_world:
            return False
        remaining = [next_op, *self._pending]
        labels = labels_referenced_by(remaining)
        stamp = stamp.adopt_untracked(labels, self._latest_world)
        self._pending_stamp = stamp
        reasons = find_stale_references(stamp, self._latest_world, labels, pose_tolerance_m=self._pose_tolerance_m)
        if not reasons:
            return False
        detail = "; ".join(reasons)
        logger.warning(
            "discarding stale plan v%d (%d ops, next=%s): %s", stamp.version, len(remaining), next_op.key, detail
        )
        self._reports.append(f"STALE_PLAN v{stamp.version} -> discarded {len(remaining)} ops: {detail}")
        self._pending.clear()
        self._pending_stamp = None
        self._stale_invalidations += 1
        return True

    def _planner_loop(self) -> None:
        consecutive_errs = 0
        while not self._stop.is_set():
            self._wake_planner.wait(timeout=0.05)
            self._wake_planner.clear()
            if self._stop.is_set():
                break
            with self._lock:
                if self._planner_calls >= self._max_planner_calls or self._planner_done:
                    break
                snap = dict(self._latest_world)
                comp_len = len(self._completed)
            if not snap:
                continue
            try:
                self._invoke_planner(snap, comp_len)
                consecutive_errs = 0
            except Exception as exc:
                consecutive_errs += 1
                with self._lock:
                    self._planner_calls += 1
                    self._reports.append(f"planner_error: {exc}")
                    if consecutive_errs >= 2:
                        self._planner_done = True
                        break

    def run(self) -> dict[str, Any]:
        """Execute the full episode and return structured metrics + official success."""
        t0 = self._t0 = time.monotonic()
        self._latest_world = self._capture_world_main_thread()
        # Turn 0 initialization (always synchronous so initial tags & multi-step queue exist).
        self._invoke_planner(self._latest_world, 0)
        self._flush_pending_tags_main_thread()

        planner_thread: threading.Thread | None = None
        if self._mode == "async":
            planner_thread = threading.Thread(target=self._planner_loop, daemon=True)
            planner_thread.start()

        ops_executed = 0
        try:
            while ops_executed < self._max_ops and (time.monotonic() - t0) < self._max_wall_s:
                if self._adapter.check_success():
                    break
                self._flush_pending_tags_main_thread()
                with self._lock:
                    if not self._pending:
                        if self._planner_done or self._planner_calls >= self._max_planner_calls:
                            break
                        if self._mode == "sync":
                            snap = dict(self._latest_world)
                            comp_len = len(self._completed)
                            need_sync_plan = True
                        else:
                            need_sync_plan = False
                            self._wake_planner.set()
                    else:
                        need_sync_plan = False
                        op = self._pending.pop(0)
                        if self._discard_if_stale_locked(op):
                            if self._mode == "async":
                                self._wake_planner.set()
                            continue
                        why = self._verified_subject_locked(op)
                        if why is not None:
                            self._reports.append(f"SKIPPED {op.key}: goal already verified ({why})")
                            continue
                        self._active_op = op
                        self._active_started_t = time.monotonic()

                if need_sync_plan:
                    self._invoke_planner(snap, comp_len)
                    self._flush_pending_tags_main_thread()
                    continue
                if self._active_op is None:
                    time.sleep(0.02)
                    continue

                op = self._active_op
                # In async mode, kick off background plan revision ONLY when pending queue is running low
                # or a fault occurred — avoids redundant back-to-back VLM calls while queue is healthy.
                if self._mode == "async":
                    with self._lock:
                        need_bg_refresh = len(self._pending) == 0 and not self._planner_done
                    if need_bg_refresh:
                        self._wake_planner.set()

                res = self._adapter.execute_skill(op.skill, op.args)
                world_after = self._capture_world_main_thread()
                ops_executed += 1
                self._ops_executed = ops_executed

                with self._lock:
                    self._latest_world = world_after
                    self._active_op = None
                    ok = bool(res.get("ok", False))
                    op_labels = op.referenced_labels
                    if ok:
                        self._faulted_labels -= op_labels
                        self._completed.append(op)
                        if self._pending_stamp is not None:
                            # Our own completed op is an expected change, not a stale-plan signal.
                            self._pending_stamp = self._pending_stamp.rebaselined(op.referenced_labels, world_after)
                        self._reports.append(f"OK {op.key} -> {json.dumps({k: v for k, v in res.items() if k in ('steps', 'success', 'grasp_mode')})}")
                        if self._mode == "sync":
                            # Blocking sync baseline: re-plan from fresh observation after every op.
                            self._pending.clear()
                    else:
                        # Event-driven safety interrupt: flush stale pending ops & wake VLM immediately!
                        self._pending.clear()
                        self._pending_stamp = None
                        self._fault_interrupts += 1
                        self._faulted_labels |= op_labels
                        fault_obj = res.get("fault") or res.get("error")
                        self._reports.append(f"FAULT {op.key} -> {fault_obj}")
                        if isinstance(fault_obj, dict) and fault_obj.get("kind") == "HorizonExceeded":
                            self._planner_done = True
                            break
                        self._wake_planner.set()

                if world_after.get("success") or self._adapter.check_success():
                    break
        finally:
            self._stop.set()
            self._wake_planner.set()
            if planner_thread is not None:
                planner_thread.join(timeout=0.2 if self._adapter.check_success() else 5.0)

        return {
            "ok": True,
            "success": self._adapter.check_success(),
            "mode": self._mode,
            "planner_calls": self._planner_calls,
            "ops_executed": ops_executed,
            "reconciled_plans": self._reconciled_plans,
            "fault_interrupts": self._fault_interrupts,
            "stale_plan_invalidations": self._stale_invalidations,
            "plan_versions": self._plan_version,
            "wall_s": round(time.monotonic() - t0, 2),
            "containment": self._latest_world.get("containment", []),
            "goal_ledger": (ledger := self._ledger(self._latest_world)),
            "goal_verified": bool(ledger) and all(e["status"] != "unmet" for e in ledger),
            "done_refusals": self._done_refusals,
            "reports": list(self._reports),
        }
