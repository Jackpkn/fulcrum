"""Simulation regression tests for physical actuation and observation isolation."""

import json
import subprocess
import numpy as np
import pytest
from agent.mcp_server import handle_rpc

mj = pytest.importorskip("mujoco")
from agent.panda_lab.workcell import ROOT, build, SIDES, HOME  # noqa: E402
from agent.panda_lab.bridge import Preview, sample, chains, project, collision  # noqa: E402
from agent.panda_lab.material import Monitor  # noqa: E402

pytestmark = pytest.mark.skipif(
    not all(
        (ROOT / "target/release" / x).is_file() for x in ["panda_motion", "panda_model"]
    ),
    reason="build the Panda binaries first",
)


def test_discoverable():
    response = handle_rpc(None, dict(method="tools/list", id=7))
    assert {"panda_run", "panda_scan"} <= {
        t["name"] for t in response["result"]["tools"]
    }


@pytest.mark.parametrize("task", ["egg", "shirt", "bottle"])
def test_joint_drives_and_sensor_boundary(task):
    m, d = build(task, 479, 1)
    assert m.nmocap == 0
    for prefix in SIDES:
        for i in range(1, 8):
            name = f"{prefix}_joint{i}"
            assert m.joint(name).type[0] == int(mj.mjtJoint.mjJNT_HINGE)
            assert m.actuator(name).trnid[0] == m.joint(name).id
            assert m.actuator(name).forcelimited[0]
        for name in [
            "link1_col",
            "link2_col",
            "link3_col",
            "link4_col",
            "link5_lower",
            "wrist_link6",
            "wrist_upper_link7",
            "hand_palm_housing",
        ]:
            assert m.geom(prefix + "_" + name).contype[0] == 1
    obs = sample(d)
    assert set(obs) == {"q", "contact", "axial", "wrist", "vac", "err"}
    assert np.allclose(obs["q"], [HOME, HOME])
    assert set(m.sensor_type) <= {
        int(x)
        for x in [
            mj.mjtSensor.mjSENS_JOINTPOS,
            mj.mjtSensor.mjSENS_TOUCH,
            mj.mjtSensor.mjSENS_ACTUATORFRC,
            mj.mjtSensor.mjSENS_FORCE,
        ]
    }
    if task == "bottle":
        assert sum(m.jnt_type == 0) == 2


def test_self_and_cross_contacts():
    assert collision("left_link4_col", "right_hand_palm_housing")
    assert collision("right_link5_lower", "bench")
    assert collision("right_link4_col", "right_link7_col")
    assert collision("left_right_finger_pad", "") is None
    assert collision("left_shoe", "bench")


def test_scene_changes_do_not_change_calibration():
    a, d = build("egg", 7, 0)
    b, e = build("egg", 19, 1)
    assert chains(a) == chains(b)
    assert sample(d) == sample(e)
    assert not np.array_equal(d.qpos[18:], e.qpos[18:])


def test_no_fixture_ids_sent():
    action = dict(
        op="lift",
        at=[[240, 190], [410, 260]],
        depth=0.022,
        span_px=30,
        rise=0.1,
        force=0.6,
    )
    depth = np.full((480, 640), 0.78)
    converted = project(depth, [action])[0]
    assert set(converted) == {"op", "at", "span", "depth", "force", "rise"}
    assert converted["at"][0][0] < 0 < converted["at"][1][0]
    assert converted["span"] > 0


def test_both_paths_checked_before_contact():
    preview = Preview("egg", np.full((480, 640), 0.85))
    m, d = preview.model, preview.data
    assert m.nq == 18
    msg = dict(check=[[HOME, HOME]], gap=[[0.03, 0.03]] * 2)
    assert preview.check(msg) is None
    # Place a synthetic depth return inside a non-finger mesh to test rejection.
    g = m.geom("left_link1_col").id
    preview.points = np.array(
        [d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g, :3]]
    )
    assert preview.check(msg) is not None


def test_controller_stops_before_command_on_preview_refusal():
    m, d = build("egg", 23, 0, empty=True)
    request = dict(
        chains=chains(m),
        initial=sample(d),
        steps=[
            dict(
                op="lift",
                at=[[-0.1, 0, 0.06], [0.1, 0, 0.06]],
                depth=0.025,
                span=0.038,
                rise=0.08,
                force=0.7,
            )
        ],
    )
    lines = subprocess.check_output(
        [ROOT / "target/release/panda_motion"],
        input=json.dumps(request) + "\nfalse\n",
        text=True,
    ).splitlines()
    assert len(lines) == 2 and "check" in json.loads(lines[0])
    assert json.loads(lines[1])["status"] == "collision forecast"


def test_material_seams_are_breakable():
    m, d = build("egg", 1, 0)
    mon = Monitor(m)
    assert m.neq == 6 and all(d.eq_active)
    mon.damage[2] = 0.007
    mon.step(d)
    assert mon.broken == {2}
    assert not d.eq_active[2] and sum(d.eq_active) == 5


def test_separate_vacuum_sensor_body():
    m, _ = build("shirt", 87, 1, empty=True)
    for side in SIDES:
        tool = m.body(side + "_vacuum").id
        assert m.geom(side + "_shoe").bodyid[0] == tool
        assert m.site(side + "_shoe").bodyid[0] == tool
        assert m.site(side + "_palm").bodyid[0] != tool


def test_camera_plan_boundary():
    from agent.panda_lab.mcp import validate

    move = dict(
        op="lift",
        at=[[80, 120], [480, 270]],
        depth=0.025,
        span_px=28,
        rise=0.08,
        force=0.6,
    )
    validate(dict(scene="egg", moves=[move]))
    for moves in (
        [],
        [dict(move, force=float("nan"))],
        [dict(move, at=[[0, 0], [640, 0]])],
        [dict(move, position=[1, 2, 3])],
    ):
        with pytest.raises(ValueError):
            validate(dict(scene="egg", moves=moves))


def test_release_height_tracks_a_raised_edge_only_near_the_target():
    from agent.panda_lab.episode import release_surface, Z

    depth = np.full((480, 640), Z)
    depth[235:245, 315:325] = Z - 0.009
    depth[242, 328] = Z - 0.049
    depth[220, 100] = Z - 0.16
    assert release_surface(depth, [0.0, 0.0, 0.0])[2] == pytest.approx(0.049)


def test_carriage_driver_is_not_an_observation():
    m, d = build("conveyor", 29, 1)
    assert m.nu == 19 and d.ctrl[-1] != 0
    assert set(sample(d)) == {"q", "vac", "wrist", "axial", "contact", "err"}
    assert set(chains(m)[0]) == {"base", "hand", "tool", "limits", "axes", "joints"}
    empty, _ = build("conveyor", 29, 1, empty=True)
    assert empty.nu == 18


def test_depth_islands_and_coverage_use_camera_only():
    from agent.panda_lab.episode import Z, peaks, surface_cloud

    depth = np.full((480, 640), Z)
    assert not peaks(depth, 0.025) and not surface_cloud(depth)
    depth[190:212, 260:283] = Z - 0.05
    depth[240:266, 330:356] = Z - 0.055
    targets = peaks(depth, 0.025)
    assert len(targets) == 2 and targets[0][0] < 0 < targets[1][0]
    assert len(surface_cloud(depth)) > 100


def test_invalid_assignment_delay():
    from agent.panda_lab.mcp import validate

    for delay in (-1, 30001, False):
        with pytest.raises(ValueError, match="delay"):
            validate(dict(scene="conveyor", delay_ms=delay))


@pytest.mark.parametrize("scene", ["pinch_towel", "pinch_shirt"])
def test_cloth_between_fingers_has_no_adhesion_or_robot_attachment(scene):
    model, _ = build(scene, 102, 1)
    assert model.nflex == 1 and model.nmocap == 0
    assert model.nu == 18 and all(model.actuator_trntype == int(mj.mjtTrn.mjTRN_JOINT))
    assert all(model.eq_type == int(mj.mjtEq.mjEQ_FLEX))
    assert not any(model.geom(i).name.endswith("_shoe") for i in range(model.ngeom))
    assert sum(model.geom(i).name.endswith("_pad") for i in range(model.ngeom)) == 4
