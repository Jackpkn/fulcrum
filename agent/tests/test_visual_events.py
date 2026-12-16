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
