"""Per-task and aggregate benchmark statistics with Wilson score intervals.

Pure functions over episode rows produced by `agent.benchmark_runner`, kept free of simulator
imports so they can be unit-tested and reused for offline re-analysis of saved JSON results.
"""

from __future__ import annotations

from typing import Any, Iterable

from agent.binomial_stats import BinomialTally

SUMMARY_CSV_FIELDS = [
    "mode",
    "task_id",
    "episodes",
    "init_states",
    "successes",
    "success_rate",
    "success_wilson_low",
    "success_wilson_high",
    "confidence",
    "contact_audited_episodes",
    "unintended_contacts_total",
    "contact_free_episodes",
    "contact_free_rate",
    "contact_free_wilson_low",
    "contact_free_wilson_high",
    "mean_wall_s",
    "mean_vlm_wall_s",
    "mean_planner_calls",
    "mean_total_tokens",
    "mean_cost_usd",
    "total_cost_usd",
]

AGGREGATE_TASK_ID = "ALL"


def _mean(items: list[dict[str, Any]], key: str) -> float:
    return sum(float(x[key]) for x in items) / len(items)


def group_statistics(items: list[dict[str, Any]], *, confidence: float) -> dict[str, Any]:
    """Success (and contact-safety, where audited) statistics for one group of episodes."""
    if not items:
        raise ValueError("cannot summarize an empty episode group")
    success = BinomialTally(sum(1 for x in items if bool(x["success"])), len(items))
    s_lo, s_hi = success.wilson(confidence)
    audited = [x for x in items if x.get("unintended_contact_count") is not None]
    out: dict[str, Any] = {
        "episodes": len(items),
        "init_states": sorted({int(x["init_state_idx"]) for x in items}),
        "successes": success.successes,
        "success_rate": success.rate,
        "success_wilson_low": s_lo,
        "success_wilson_high": s_hi,
        "confidence": float(confidence),
        "contact_audited_episodes": len(audited),
        "unintended_contacts_total": None,
        "contact_free_episodes": None,
        "contact_free_rate": None,
        "contact_free_wilson_low": None,
        "contact_free_wilson_high": None,
        "mean_wall_s": _mean(items, "wall_s"),
        "mean_vlm_wall_s": _mean(items, "vlm_wall_s"),
        "mean_planner_calls": _mean(items, "planner_calls"),
        "mean_total_tokens": _mean(items, "total_tokens"),
        "mean_cost_usd": round(sum(float(x.get("cost_usd") or 0.0) for x in items) / len(items), 4),
        "total_cost_usd": round(sum(float(x.get("cost_usd") or 0.0) for x in items), 4),
    }
    if audited:
        free = BinomialTally(sum(1 for x in audited if int(x["unintended_contact_count"]) == 0), len(audited))
        c_lo, c_hi = free.wilson(confidence)
        out.update(
            {
                "unintended_contacts_total": sum(int(x["unintended_contact_count"]) for x in audited),
                "contact_free_episodes": free.successes,
                "contact_free_rate": free.rate,
                "contact_free_wilson_low": c_lo,
                "contact_free_wilson_high": c_hi,
            }
        )
    return out


def summarize_episodes(rows: Iterable[dict[str, Any]], *, confidence: float) -> dict[str, Any]:
    """`{mode: {"aggregate": stats, "per_task": {task_id: stats}}}` over all episode rows."""
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(str(row["mode"]), []).append(row)
    summary: dict[str, Any] = {}
    for mode, items in by_mode.items():
        by_task: dict[str, list[dict[str, Any]]] = {}
        for row in items:
            by_task.setdefault(str(row["task_id"]), []).append(row)
        summary[mode] = {
            "aggregate": group_statistics(items, confidence=confidence),
            "per_task": {str(tid): group_statistics(t_items, confidence=confidence) for tid, t_items in sorted(by_task.items())},
        }
    return summary


def summary_csv_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten `summarize_episodes` output into one CSV row per (mode, task) plus aggregates."""
    rows: list[dict[str, Any]] = []
    for mode, block in summary.items():
        for task_id, stats in block["per_task"].items():
            rows.append(_csv_row(mode, task_id, stats))
        rows.append(_csv_row(mode, AGGREGATE_TASK_ID, block["aggregate"]))
    return rows


def _csv_row(mode: str, task_id: str, stats: dict[str, Any]) -> dict[str, Any]:
    row = {"mode": mode, "task_id": task_id}
    for key in SUMMARY_CSV_FIELDS[2:]:
        val = stats[key]
        if key == "init_states":
            val = ";".join(str(v) for v in val)
        row[key] = "" if val is None else val
    return row
