"""Exercise the native visual cache through the actual motion bridge."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.motion.visual import VisualEvents


@pytest.fixture
def visual():
    frame = SimpleNamespace(
        camera="test",
        rgb=np.zeros((18, 21, 3), np.uint8),
        depth_m=np.ones((18, 21)),
        fx=10,
        fy=10,
        cx=10,
        cy=10,
        z_sign=1,
        cam_pos=(0, 0, 0),
        cam_rot=tuple(np.eye(3).flat),
    )
    return VisualEvents(
        SimpleNamespace(
            a=SimpleNamespace(_last_ov_frame=frame), refresh=lambda: None, preview=None
        )
    )


def test_camera_motion_invalidates_all_tiles(visual):
    visual.observe({})
    visual.observe({})
    assert visual.events[-1]["reused"] == 4
    visual.session.a._last_ov_frame.cam_pos = (0, 0, 1)
    visual.observe({})
    assert visual.events[-1]["dirty"] == 4


def test_no_duplicate_view_or_stale_reuse(visual):
    visual.observe({})
    render = lambda world: dict(world, _images_b64=["image"])
    assert visual.prepare({}, render)["_images_b64"]
    repeat = visual.prepare({}, render)
    assert not repeat["_images_b64"]
    assert "FAULT" in visual.describe("  - [1] uv=[]\nFAULT", repeat)
    assert not visual.speculate("carry")
    visual.observe({})
    assert visual.prepare({}, render)["_images_b64"]
    visual.session.preview = "new"
    assert visual.prepare({}, render)["_images_b64"]


def test_independent_continuation_requires_stable_tags():
    from agent.async_orchestrator import PlanOp
    from agent.motion.lookahead import Lookahead

    gate = Lookahead()
    world = dict(objects=[dict(label=k, pos_world=[i, 0., 0.])
                          for i, k in enumerate(("a", "b", "bin"))],
                 containment=[], gripper_state={})
    def carry(k):
        return [PlanOp("carry", dict(label=k, target_label="bin"))]

    assert not gate.begin(carry("a"), world, 1)
    assert gate.begin(carry("a"), world, 3)
    assert gate.admit(carry("b"), world, .01)
    assert not gate.admit(carry("a"), world, .01)
    assert not gate.admit(carry("unknown"), world, .01)
    world["objects"][2]["pos_world"][0] += .05
    assert not gate.admit(carry("b"), world, .01)


def test_confirmation_reuses_coordinates_only_within_observation(visual):
    from agent.motion.schema import confirm_bindings

    world = {"clusters": [{"cluster_id": 2}]}
    reply = {"tags": [{"label": "dish", "cluster_id": 2, "confirm_box": [1, 1, 8, 8]}]}
    visual.observe(world)
    visual.prepare(world, lambda _: {"clusters": [{"cluster_id": 2, "pixel_uv": [4, 5]}]})
    repeat = visual.prepare(world, lambda _: pytest.fail("unexpected render"))
    assert confirm_bindings(reply, repeat, 20) == reply
    visual.observe(world)
    visual.prepare(world, lambda _: {"clusters": []})
    assert visual.prepare(world, lambda _: pytest.fail("unexpected render"))["clusters"] == []
