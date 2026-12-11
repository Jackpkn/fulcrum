"""Robota-RSI Microbenchmark & Executable Skill Consolidation on Real Scanned YCB Objects.

Evaluates and evolves AST-sandboxed composite manipulation skills (`CodeRsiEvolutionLoop`) over
real Yale-CMU-Berkeley `google_16k` 3D laser-scanned meshes (`029_plate` x2, `011_banana`,
`017_orange`) under 100% pure RGB-D perception (`libfulcrum_memory.dylib`).
"""

from __future__ import annotations

import time
from typing import Any

from evals.common.binomial_stats import BinomialTally
from evals.ycb.ycb_real_adapter import YcbRealAdapter, YcbTaskName
from evals.rsi.acceptance import CandidateEvaluation
from evals.rsi.code_rsi import CodeRsiEvolutionLoop, CompositeSkillRegistry

# Initial unconsolidated candidate (v0): grabs clusters by raw index without affordance matching
# or post-stage verification, failing when random spawn order permutes cluster IDs.
V0_NAIVE_YCB_PACK_SKILL = """
def pack_plates_and_fruit(adapter, args):
    w = adapter.observe_world()
    cls = w["clusters"]
    if len(cls) < 2:
        return {"ok": False, "reason": "insufficient_clusters"}
    adapter.execute_skill("tag_object", {"cluster_id": cls[0]["cluster_id"], "label": "plate_1", "is_container": True})
    adapter.execute_skill("tag_object", {"cluster_id": cls[1]["cluster_id"], "label": "item_2"})
    r = adapter.execute_skill("carry", {"label": "item_2", "target_label": "plate_1"})
    return {"ok": bool(adapter.check_success()), "calls": 3, "last": r}
""".strip()


# Consolidated Robota-RSI skill (v1): binds clusters strictly by live 3D C-ABI affordances
# (`is_thin_plate`, `curved_spine`, and compact rolling spheroid geometry), stacks `plate_2`
# concentrically onto `plate_1` with bounded R=2 verification, then packs `banana` and `orange`.
V1_CONSOLIDATED_YCB_PACK_SKILL = """
def pack_plates_and_fruit(adapter, args):
    w = adapter.observe_world()
    plates = []
    bananas = []
    oranges = []
    for c in w["clusters"]:
        he = c["half_extents"]
        max_xy = max(float(he[0]), float(he[1]))
        min_xy = max(0.0001, min(float(he[0]), float(he[1])))
        hz = float(he[2])
        if c.get("is_thin_plate"):
            plates.append(c)
        elif c.get("curved_spine"):
            bananas.append(c)
        elif (max_xy / min_xy) <= 1.28 and (2.0 * max_xy) <= 0.098 and (0.52 <= (hz / max_xy) <= 1.45):
            oranges.append(c)

    if not plates:
        return {"ok": False, "stage": "perceive_plates"}

    plates_sorted = sorted(plates, key=lambda item: float(item["centroid"][1]))
    base_cl = plates_sorted[-1]
    calls = 0
    adapter.execute_skill("tag_object", {"cluster_id": base_cl["cluster_id"], "label": "plate_1", "is_container": True})
    calls += 1
    top_plate_lbl = "plate_1"
    if len(plates_sorted) >= 2:
        top_cl = plates_sorted[0]
        adapter.execute_skill("tag_object", {"cluster_id": top_cl["cluster_id"], "label": "plate_2", "is_container": True})
        calls += 1
        top_plate_lbl = "plate_2"
    if bananas:
        adapter.execute_skill("tag_object", {"cluster_id": bananas[0]["cluster_id"], "label": "banana"})
        calls += 1
    if oranges:
        adapter.execute_skill("tag_object", {"cluster_id": oranges[0]["cluster_id"], "label": "orange"})
        calls += 1

    if len(plates_sorted) >= 2:
        r_st = adapter.execute_skill("stack", {"top_label": "plate_2", "base_label": "plate_1"})
        calls += 1
        if not r_st.get("ok"):
            return {"ok": False, "stage": "stack_plates", "receipt": r_st, "calls": calls}

    if bananas:
        r_b = adapter.execute_skill("carry", {"label": "banana", "target_label": top_plate_lbl})
        calls += 1
        if not r_b.get("ok"):
            return {"ok": False, "stage": "carry_banana", "receipt": r_b, "calls": calls}

    if oranges:
        r_o = adapter.execute_skill("carry", {"label": "orange", "target_label": top_plate_lbl})
        calls += 1
        if not r_o.get("ok"):
            return {"ok": False, "stage": "carry_orange", "receipt": r_o, "calls": calls}

    return {"ok": bool(adapter.check_success()), "calls": calls}
""".strip()


def evaluate_ycb_composite_skill(
    registry: CompositeSkillRegistry,
    skill_name: str = "pack_plates_and_fruit",
    *,
    task_name: YcbTaskName = "stack_plates_and_pack_fruit",
    seeds: list[int] | None = None,
) -> tuple[float, float, float, dict[str, Any]]:
    """Run real physical YCB rollouts across `seeds` and return `(sr, cost_steps, mean_wall_ms, diag)`."""
    trial_seeds = list(seeds) if seeds is not None else [0, 1]
    ad = YcbRealAdapter(task_name=task_name, seed=trial_seeds[0], fuse_wrist_depth=False)
    try:
        successes = 0
        total_steps = 0
        total_wall_ms = 0.0
        per_seed: list[dict[str, Any]] = []
        for idx, s in enumerate(trial_seeds):
            if idx > 0:
                ad.reset(seed=s)
            t0 = time.perf_counter()
            out = registry.invoke(skill_name, ad, {})
            wall_ms = (time.perf_counter() - t0) * 1000.0
            grade = ad.grade_physics()
            ok = bool(grade.get("success", False))
            if ok:
                successes += 1
            total_steps += ad.total_steps
            total_wall_ms += wall_ms
            per_seed.append(
                {
                    "seed": s,
                    "ok": ok,
                    "steps": ad.total_steps,
                    "wall_ms": round(wall_ms, 1),
                    "skill_out": out,
                    "grade": grade,
                }
            )
        n = max(1, len(trial_seeds))
        return (
            successes / n,
            total_steps / n,
            total_wall_ms / n,
            {"trials": per_seed},
        )
    finally:
        ad.close()


def evaluate_ycb_candidate(
    registry: CompositeSkillRegistry,
    skill_name: str,
    *,
    task_name: YcbTaskName,
    heldout_seeds: list[int],
    regression_seeds: list[int],
) -> CandidateEvaluation:
    """Evaluate one warm rollout pass and split it into held-out and regression-suite evidence."""
    held = [int(s) for s in heldout_seeds]
    regr = [int(s) for s in regression_seeds]
    if not held or not regr:
        raise ValueError("heldout_seeds and regression_seeds must both be non-empty")
    overlap = sorted(set(held) & set(regr))
    if overlap:
        raise ValueError(f"held-out and regression seeds must be disjoint, overlap={overlap}")
    _, cost, wall_ms, diag = evaluate_ycb_composite_skill(registry, skill_name, task_name=task_name, seeds=held + regr)
    by_seed = {int(tr["seed"]): bool(tr["ok"]) for tr in diag["trials"]}
    return CandidateEvaluation(
        heldout=BinomialTally(sum(by_seed[s] for s in held), len(held)),
        regression_outcomes={f"seed_{s}": by_seed[s] for s in regr},
        mean_cost_score=cost,
        mean_wall_ms=wall_ms,
        diagnostics={
            "trials": [tr for tr in diag["trials"] if int(tr["seed"]) in set(held)],
            "regression_trials": [tr for tr in diag["trials"] if int(tr["seed"]) in set(regr)],
        },
    )


def run_ycb_code_rsi_consolidation(
    *,
    task_name: YcbTaskName,
    heldout_seeds: list[int],
    regression_seeds: list[int],
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Execute one full Robota-RSI `v0 -> v1` code-evolution & retention cycle on real YCB scans."""

    def _eval(reg: CompositeSkillRegistry) -> CandidateEvaluation:
        return evaluate_ycb_candidate(
            reg,
            "pack_plates_and_fruit",
            task_name=task_name,
            heldout_seeds=heldout_seeds,
            regression_seeds=regression_seeds,
        )

    def _revise(_cur_src: str, _diag: dict[str, Any]) -> str:
        return V1_CONSOLIDATED_YCB_PACK_SKILL

    loop = CodeRsiEvolutionLoop(
        "pack_plates_and_fruit",
        V0_NAIVE_YCB_PACK_SKILL,
        _eval,
        _revise,
        confidence=confidence,
    )
    v0_sr = loop.best.success_rate
    v0_diag = loop.best.diagnostics
    retained, reason, best = loop.step()
    v1_hist = loop.history[-1]
    return {
        "task_name": task_name,
        "heldout_seeds": list(heldout_seeds),
        "regression_seeds": list(regression_seeds),
        "v0_success_rate": v0_sr,
        "v1_success_rate": float(v1_hist.get("success_rate", best.success_rate)),
        "retained": retained,
        "reason": reason,
        "decision": v1_hist.get("decision"),
        "mean_steps": round(best.mean_cost_score, 1),
        "mean_wall_ms": round(best.mean_wall_ms, 1),
        "v0_diagnostics": v0_diag,
        "v1_diagnostics": v1_hist.get("diagnostics", best.diagnostics),
    }
