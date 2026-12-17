from .panel import history, select


def test_panel_is_distinct_and_reproducible(tmp_path):
    (tmp_path / "libero_90_task_5_seed18_async.mp4").touch()
    (tmp_path / "old.json").write_text(
        '{"runs":[{"suite":"libero_10","task_id":3,"init_state_idx":23}]}'
    )
    seen = history([tmp_path])
    assert seen == {("libero_90", 5, 18), ("libero_10", 3, 23)}
    first = select(seen, 1234)
    assert first == select(seen, 1234)
    assert len({(r["suite"], r["task_id"]) for r in first}) == len(first) == 100
    assert not any(r["prior_task"] for r in first)


def test_repeated_goals_exclude_used_states():
    first = select(set(), 1)
    seen = {(r["suite"], r["task_id"], r["init_state_idx"]) for r in first}
    assert all(
        (r["suite"], r["task_id"], r["init_state_idx"]) not in seen
        for r in select(seen, 1)
    )


def test_collect_rejects_ambiguous_shards(tmp_path):
    import json
    import pytest
    from .report import collect

    roots = [tmp_path / "first", tmp_path / "resumed"]
    for path in roots:
        (path / "000").mkdir(parents=True)
        (path / "000" / "result.json").write_text("{}")
        (path / "manifest.json").write_text(json.dumps({"rows": select(set(), 7)}))
    with pytest.raises(ValueError, match="exactly one"):
        list(collect(roots))


def test_event_and_goal_are_independent():
    from .report import outcome

    assert (
        outcome(
            dict(
                success=True, reports=["FAULT carry -> {'kind': 'PlacementUnverified'}"]
            )
        )
        == "PlacementUnverified"
    )
    assert outcome(dict(success=False, reports=["OK carry"])) == "Goal unmet"


def test_adaptive_cost_is_unknown_and_overlap_is_not_acceptance():
    from .report import planning_metrics
    import pytest

    row = dict(adaptive=True, planner_calls=2, usage=[dict(unmetered=True)] * 2,
               overlap_s=1.25, discarded_lookahead=1, cost_usd=0, total_tokens=0,
               lookahead=[dict(start=True), dict(commit=False)])
    result = planning_metrics(row)
    assert result["lookahead_accepted"] == 0 and result["discarded"] == 1
    assert result["total_tokens"] is None and result["cost_usd"] is None
    with pytest.raises(ValueError):
        planning_metrics(dict(row, usage=[]))
