"""Exercise native motion proposals without a simulator or a model key."""

from types import SimpleNamespace
import time
import numpy as np
import pytest
from agent.motion_program import validate, proposals, MotionSession, MotionStop
from agent.async_orchestrator import EventDrivenAsyncOrchestrator
from agent.tests.test_async_and_predicates import _MockAsyncAdapter


def carry(label):
    return dict(
        skill="carry",
        args=dict(label=label, target_label="bin", via=[[0.5, 0.04, 0.01]]),
    )


@pytest.mark.parametrize("fault,tags", [(True, False), (False, True), (False, False)])
def test_overlap(fault, tags):
    a = _MockAsyncAdapter(fail_first_carry=fault)

    def planner(prompt, w):
        if not a.executed_skills and not planner.started:
            planner.started = True
            return dict(plan=[carry("a")], more=True)
        time.sleep(0.02)
        return dict(
            plan=[carry("b")], tags=[dict(label="late", cluster_id=5)] if tags else []
        )

    planner.started = False
    r = EventDrivenAsyncOrchestrator(
        a,
        planner,
        goal="put both in bin",
        mode="async",
        max_planner_calls=2,
        pose_tolerance_m=0.01,
    ).run()
    assert r["planner_calls"] == 2 and r["overlap_s"] > 0
    assert r["discarded_lookahead"] == int(tags or fault)
    assert a.executed_skills == (
        ["carry:a"] if tags or fault else ["carry:a", "carry:b"]
    )


def test_queue_no_extra_call():
    a = _MockAsyncAdapter()
    r = EventDrivenAsyncOrchestrator(
        a,
        lambda *_: dict(plan=[carry("a"), carry("b")]),
        goal="both",
        mode="async",
        pose_tolerance_m=0.01,
    ).run()
    assert r["success"] and r["planner_calls"] == 1 and r["overlap_s"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(more="yes"),
        dict(plan=[None]),
        dict(
            plan=[
                dict(skill="pinch_pull", args=dict(label="cloth", target_xyz=[0] * 3))
            ]
        ),
        dict(plan=[dict(skill="inspect", args={"label": "a", "_proposal": {}})]),
    ],
)
def test_reject(bad):
    with pytest.raises(ValueError):
        validate(bad, 256)


def test_native_routes_bound_to_profile():
    req = dict(
        start=[0, 0, 0.3],
        end=[0.4, 0, 0.2],
        hover=0.3,
        min=[-1] * 3,
        max=[1] * 3,
        half=[0.02] * 3,
        via=[[0.4, 0.02, 0]],
        obstacles=[],
    )
    result = proposals(req)
    assert len(result) == 4 and next(r for r in result if r["id"] == 0)["points"][
        0
    ] == pytest.approx([0.16, 0.02, 0.3])
    with pytest.raises(ValueError):
        proposals(dict(req, max=[0.3, 1, 1]))


def test_feedback():
    p = np.zeros(3)
    f = np.zeros(3)
    a = SimpleNamespace(
        _cam_size=256, _ee_pos=lambda: p, _robot=lambda: SimpleNamespace(ee_force=f)
    )
    s = MotionSession(a)
    try:
        s.previous = None
        s.reverse = 0.0
        s.record = {}
        s.zero = f.copy()
        s.limit = 4.0
        f[0] = 3
        cmd = np.array([1.0, 0, 0, 0, 0, 0, 1])
        assert s.before_step(cmd)[0] == 0.5
        f[0] = 5
        with pytest.raises(MotionStop, match="ForceLimit"):
            s.before_step(cmd)
        s.limit = None
        for _ in range(2):
            p[0] -= 0.006
            s.before_step(cmd)
        p[0] -= 0.006
        with pytest.raises(MotionStop, match="TrackingDiverged"):
            s.before_step(cmd)
    finally:
        s.close()


def test_persistent_sweep_evidence(tmp_path):
    a = SimpleNamespace(_cam_size=256, _tags={"a": {}})
    for _ in range(5):
        session = MotionSession(a, tmp_path / "routes.sqlite")
        session.key = "shape"
        session.record = {
            "route_id": 2,
            "sweeps": [{"id": 1, "ok": False}, {"id": 0, "ok": False}],
        }
        session.learn({"ok": True, "release_xyz": [0, 0, 0], "placement_verified": True}, {"label": "a"})
        session.close()
    session = MotionSession(a, tmp_path / "routes.sqlite")
    assert (
        session.db.execute("SELECT counts FROM routes").fetchone()[0] == "[0, -3, 3, 0]"
    )
    session.close()


def test_profile_screen():
    from agent.motion_program import screen_profile

    profile = _MockAsyncAdapter().profile
    trace = [dict(sweeps=[dict(ok=True, path=[[0.4, 0, 0.3]])])]
    assert screen_profile(trace, profile, [0, 0, 0], np.eye(3))["within_bounds"]
    assert not screen_profile(trace, profile, [1, 0, 0], np.eye(3))["within_bounds"]
    assert not screen_profile([], profile, [0, 0, 0], np.eye(3))["within_bounds"]
    with pytest.raises(ValueError):
        screen_profile(trace, profile, [0, 0, 0], -np.eye(3))


def test_failed_tag_invalidates_old_binding():
    a = _MockAsyncAdapter()

    def fail(skill, args):
        assert skill == "tag_object"
        return {"ok": False}

    a.execute_skill = fail
    r = EventDrivenAsyncOrchestrator(
        a,
        lambda *_: dict(tags=[dict(label="a", cluster_id=1)], plan=[carry("a")]),
        goal="move a",
        mode="async",
        max_planner_calls=1,
        pose_tolerance_m=0.01,
    ).run()
    assert r["ops_executed"] == 0 and "TAG_FAILED a" in r["reports"]


@pytest.mark.parametrize("dof", [4, 6, 7, 14])
def test_rotated_support_and_joint_stopping(dof):
    axes = np.tile([0.0, 0.0, -1.0, 1.0, 2.0], (dof, 1))
    a = SimpleNamespace(
        _cam_size=256,
        profile=SimpleNamespace(dof=dof, gripper_max_width_m=0.08),
        _last_clusters=[
            dict(centroid=[1, 2, 3], half_extents=[0.03] * 3),
            dict(centroid=[1, 2.07, 3], half_extents=[0.03] * 3),
        ],
        braking_state=lambda: (axes, 0.02),
        support_frame=[
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
    )
    s = MotionSession(a)
    try:
        s.refresh()
        assert s.sectors[(1, 2, 3)]["mask"] & 1 == 0
        s.refresh()
        assert s.updates[-1]["updated"] == 0
        a._last_clusters.pop()
        s.refresh()
        assert s.updates[-1]["unknown"] == 1
        axes[-1, :2] = [0.95, 0.5]
        with pytest.raises(MotionStop, match="StoppingDistance"):
            s.before_step(np.zeros(7))
    finally:
        s.close()


def test_delicate_item_requires_measured_finger_loads():
    a = SimpleNamespace(_cam_size=256, _tags={"object": {}, "bin": {}})
    s = MotionSession(a)
    try:
        result = s.execute(
            "carry", dict(label="object", target_label="bin", handling="fragile")
        )
        assert result["fault"]["kind"] == "CalibratedGripRequired"
        s.fragile = (1.0, 0.1)
        a.pinch_readings = lambda: (0.2, 0.8, 0.02)
        cmd = s.check_pinch(np.ones(7))
        assert cmd[-1] == 0.0 and cmd[0] == pytest.approx(0.2)
        a.pinch_readings = lambda: (0.2, 1.0, 0.02)
        with pytest.raises(MotionStop, match="ForceLimit"):
            s.check_pinch(np.ones(7))
    finally:
        s.close()


def test_relocate_requires_free_surface():
    a = SimpleNamespace(
        _cam_size=256,
        _tags={"vessel": dict(half_extents=[0.03] * 3)},
        _last_clusters=[dict(centroid=[0.0, 0.0, 0.04], half_extents=[0.03] * 3)],
        _table_z=0.0,
        query_pixels_3d=lambda uv: [dict(world_xyz=[0.0, 0.0, 0.0])],
        profile=SimpleNamespace(workspace_min_m=[-1] * 3, workspace_max_m=[1] * 3),
        execute_skill=lambda name, args: dict(
            ok=True, name=name, point=args["target_xyz"]
        ),
    )
    s = MotionSession(a)
    try:
        args = dict(label="vessel", surface_uv=[100, 100])
        assert s.execute("relocate", args)["fault"]["kind"] == "OccupiedSurface"
        a._last_clusters.clear()
        assert s.execute("relocate", args)["name"] == "carry"
    finally:
        s.close()


def test_memory_skips_failed_approach_but_preserves_clearance(tmp_path):
    fake = SimpleNamespace(
        _cam_size=256,
        profile=SimpleNamespace(dof=6, name="test", gripper_max_width_m=0.08),
        _tags={
            "cup": {
                "pos_world": [0, 0, 0],
                "half_extents": [0.04] * 3,
                "is_hollow_open": True,
            },
            "plate": {"half_extents": [0.07, 0.07, 0.01]},
        },
        execute_skill=lambda *_: {"ok": False, "fault": {"kind": "GripperSlipped"}},
    )
    for choice in [0, 3]:
        s = MotionSession(fake, tmp_path / "experience.sqlite")
        try:
            s.sectors = {(0, 0, 0): dict(preferred=0, mask=9)}
            s.execute(
                "carry",
                dict(
                    label="cup",
                    target_label="plate",
                    grasp_mode="rim",
                    approach_dir=[1, 0, 0],
                ),
            )
            assert s.record["selected_sector"] == choice
        finally:
            s.close()


def test_unconfirmed_release_cannot_train_route_or_grip(tmp_path):
    a = SimpleNamespace(_cam_size=256, _tags={"a": {}})
    s = MotionSession(a, tmp_path / "routes.sqlite")
    try:
        s.key = "shape"
        s.record = {"route_id": 2, "sweeps": []}
        args = {"label": "a", "target_label": "b"}
        result = {"ok": True, "release_xyz": [0, 0, 0]}
        s.learn(result, args)
        s.learn_grip(("shape", 2), result, args)
        assert not s.grips and not s.ratings
        s.learn_grip(("shape", 2), {"fault": {"kind": "GripperEmpty"}}, args)
        assert s.grips["shape", 2] == -1
        s.learn_grip(("shape", 2), dict(result, placement_verified=True), args)
        assert s.grips["shape", 2] == 0
    finally:
        s.close()
