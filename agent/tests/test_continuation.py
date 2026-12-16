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
