"""Per-task / aggregate benchmark statistics with Wilson intervals and contact-safety columns."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from typing import Any

import pytest

from agent.benchmark_stats import SUMMARY_CSV_FIELDS, summarize_episodes, summary_csv_rows
from agent.binomial_stats import wilson_interval


def _row(task_id: int, seed: int, success: bool, contacts: int | None, mode: str = "async") -> dict[str, Any]:
    return {
        "task_id": task_id,
        "init_state_idx": seed,
        "mode": mode,
        "success": success,
        "wall_s": 10.0,
        "vlm_wall_s": 4.0,
        "planner_calls": 3,
        "total_tokens": 1000,
        "unintended_contact_count": contacts,
    }


def test_summary_reports_per_task_and_aggregate_wilson_intervals(tmp_path: Path) -> None:
    rows = [_row(0, s, s < 8, 0) for s in range(10)]  # task 0: 8/10, all audited & contact-free
    rows += [_row(1, s, s < 5, (1 if s == 0 else 0) if s < 4 else None) for s in range(10)]  # task 1: 5/10
    summary = summarize_episodes(rows, confidence=0.95)["async"]

    t0 = summary["per_task"]["0"]
    assert (t0["successes"], t0["episodes"], t0["init_states"]) == (8, 10, list(range(10)))
    assert t0["success_wilson_low"] == pytest.approx(0.4902, abs=1e-4)
    assert t0["success_wilson_high"] == pytest.approx(0.9433, abs=1e-4)
    assert t0["contact_free_episodes"] == 10 and t0["unintended_contacts_total"] == 0

    t1 = summary["per_task"]["1"]
    assert t1["success_wilson_low"] == pytest.approx(0.2366, abs=1e-4)
    # Only the 4 audited episodes enter the safety statistics; unaudited ones are never counted as safe.
    assert t1["contact_audited_episodes"] == 4 and t1["unintended_contacts_total"] == 1
    assert t1["contact_free_rate"] == pytest.approx(0.75)

    agg = summary["aggregate"]
    lo, hi = wilson_interval(13, 20, 0.95)
    assert agg["successes"] == 13 and agg["success_wilson_low"] == pytest.approx(lo) and agg["success_wilson_high"] == pytest.approx(hi)

    out = tmp_path / "summary.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(summary_csv_rows({"async": summary}))
    parsed = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["task_id"] for r in parsed] == ["0", "1", "ALL"]
    assert float(parsed[0]["success_wilson_low"]) == pytest.approx(0.4902, abs=1e-4)


def test_unaudited_groups_report_no_safety_numbers() -> None:
    summary = summarize_episodes([_row(3, 0, True, None), _row(3, 1, False, None)], confidence=0.9)
    stats = summary["async"]["per_task"]["3"]
    assert stats["contact_audited_episodes"] == 0
    assert stats["contact_free_rate"] is None and stats["unintended_contacts_total"] is None
    assert summary_csv_rows(summary)[0]["contact_free_rate"] == ""
    with pytest.raises(ValueError):
        summarize_episodes([_row(3, 0, True, None)], confidence=1.5)


def test_benchmark_cli_requires_explicit_seeds_confidence_and_tolerance() -> None:
    src = (Path(__file__).resolve().parents[1] / "benchmark_runner.py").read_text(encoding="utf-8")
    required: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            kw = {k.arg: k.value for k in node.keywords}
            if isinstance(kw.get("required"), ast.Constant) and kw["required"].value is True:
                required.add(node.args[0].value)  # type: ignore[attr-defined]
    assert {"--init-states", "--confidence", "--plan-pose-tolerance-m"} <= required
