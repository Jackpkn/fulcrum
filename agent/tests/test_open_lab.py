"""Regression checks using synthetic images and recorded sensor interfaces only."""

import numpy as np
import pytest
from agent.mcp_server import handle_rpc

pytest.importorskip("mujoco")
from agent.open_lab.episode import project, ray, track_edge, Z  # noqa: E402
from agent.open_lab.world import make  # noqa: E402


def test_vision_tools_are_discoverable():
    response = handle_rpc(None, dict(method="tools/list", id=7))
    assert {"vision_execute", "vision_scan"} <= {
        t["name"] for t in response["result"]["tools"]
    }


def test_depth_missing():
    with pytest.raises(ValueError):
        ray(np.full((480, 640), np.nan), [320, 240])


def test_projection_uses_depth_and_changes_with_camera_input():
    cmd = dict(op="lift", at=[330, 260], span_px=32)
    a, b = [project(np.full((480, 640), z), [cmd])[0] for z in (0.65, 0.8)]
    assert a["at"][0] < b["at"][0] and a["span"] < b["span"]
    assert a["at"][2] == pytest.approx(0.2)
    assert cmd["at"] == [330, 260]


def test_no_hem_in_empty_scene():
    assert not track_edge(
        np.full((480, 640), Z), [[-0.1, -0.09, 0.01], [0.1, -0.09, 0.01]]
    )


def test_hem_moves_with_depth_patch():
    depth = np.full((480, 640), Z)
    depth[180:310, 250:394] = Z - 0.012
    pair = [[-0.08, -0.08, 0.01], [0.08, -0.08, 0.01]]
    before = track_edge(depth, pair)
    after = track_edge(np.roll(depth, 15, axis=1), pair)
    assert len(before) == len(after) == 6
    assert after[0] > before[0] and after[3] > before[3]


@pytest.mark.parametrize("task,n", [("cap", 10), ("carton", 10), ("shirt", 8)])
def test_only_robot_sensors(task, n):
    import mujoco as mj

    model, data = make(task, 42, 0)
    assert len(data.sensordata) == n
    assert set(model.sensor_type) <= {
        int(mj.mjtSensor.mjSENS_JOINTPOS),
        int(mj.mjtSensor.mjSENS_TOUCH),
        int(mj.mjtSensor.mjSENS_ACTUATORFRC),
    }
    assert model.nmocap == 0
