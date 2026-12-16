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
