from agent.async_orchestrator import EventDrivenAsyncOrchestrator
from agent.planning.continuation import frame_bound
from agent.tests.test_async_and_predicates import _MockAsyncAdapter


def test_scene_coordinates_expire():
    for key in ("surface_uv", "box_uv", "grasp_uv", "cluster_id"):
        assert frame_bound({"plan": [{"args": {key: 1}}]})
    assert not frame_bound({"args": {"label": "box_uv"}})


def test_identical_fault_cannot_reexecute_without_progress():
    adapter = _MockAsyncAdapter(fail_first_carry=True)

    def planner(prompt, world):
        return {"plan": [{"skill": "carry", "args": {"label": "a", "target_label": "bin"}}]}

    result = EventDrivenAsyncOrchestrator(
        adapter, planner, goal="put both in bin", mode="async",
        max_planner_calls=3, pose_tolerance_m=.01,
    ).run()
    assert adapter.executed_skills == ["carry:a"]
    assert any("BLOCKED" in line for line in result["reports"])


def test_lookahead_runs_during_first_queued_action():
    from threading import Event

    started = Event()
    a = _MockAsyncAdapter()
    execute = a.execute_skill

    def checked(skill, args):
        if args["label"] == "c":
            assert started.wait(1)
        return execute(skill, args)

    a.execute_skill = checked
    calls = []

    def planner(prompt, world):
        calls.append(prompt)
        if len(calls) > 1:
            started.set()
        labels = ["c", "a"] if len(calls) == 1 else ["b"]
        return dict(plan=[dict(skill="carry", args=dict(label=k)) for k in labels],
                    more=len(calls) == 1)

    result = EventDrivenAsyncOrchestrator(
        a, planner, goal="sort", mode="async", max_planner_calls=2,
        pose_tolerance_m=.01,
    ).run()
    assert result["success"]
    assert a.executed_skills == ["carry:c", "carry:a", "carry:b"]


def test_shared_destination_loss_or_motion_cancels_continuation():
    for new_pos in (None, [0.5, 0., 0.], [float("nan"), 0., 0.]):
        a = _MockAsyncAdapter()
        observe = a.observe_world

        def scene():
            world = observe()
            pos = new_pos if a.executed_skills else [0.2, 0., 0.]
            if pos is not None:
                world["objects"] = [dict(label="bin", pos_world=pos, half_extents=[.04]*3)]
            return world

        a.observe_world = scene
        calls = []

        def planner(prompt, world):
            calls.append(prompt)
            label = "a" if len(calls) == 1 else "b"
            return dict(plan=[dict(skill="carry", args=dict(label=label, target_label="bin"))],
                        more=label == "a")

        r = EventDrivenAsyncOrchestrator(
            a, planner, goal="sort", mode="async", max_planner_calls=2,
            pose_tolerance_m=.01,
        ).run()
        assert a.executed_skills == ["carry:a"]
        assert r["stale_plan_invalidations"] == 1


def test_unrelated_progress_keeps_measured_failed_approach():
    from agent.async_orchestrator import PlanOp
    from agent.planning.continuation import FailedAttempts

    failures = FailedAttempts(.01)
    world = dict(containment=[], gripper_state={}, objects=[
        dict(label="cup", pos_world=[0., 0., 0.]),
        dict(label="bin", pos_world=[0.3, 0., 0.]),
    ])
    failed = PlanOp("carry", dict(label="cup", target_label="bin"))
    failures.record(failed, world)
    failures.progress(PlanOp("carry", dict(label="book", target_label="bin")).moved_labels)
    assert failures.repeated(failed, world)
    world["objects"][0]["pos_world"][0] += .05
    assert not failures.repeated(failed, world)
