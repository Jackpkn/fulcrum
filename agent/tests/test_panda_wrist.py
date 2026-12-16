"""The optional RGB rig must leave actuation and the old MCP contract intact."""

import cv2
import numpy as np
import pytest

from agent.panda_lab import mcp
from agent.panda_lab.workcell import ROOT, SIDES, build
from agent.panda_lab.wrist import local_motion


@pytest.mark.skipif(
    not (ROOT / "target/release/panda_model").exists(), reason="build panda_model"
)
def test_cameras_move_with_each_hand_without_new_actuators():
    base, _ = build("pinch_shirt", 2, 0)
    rig, _ = build("pinch_shirt", 2, 0, wrist_rgb=True)
    assert rig.ncam == base.ncam + 2
    assert (rig.nu, rig.ngeom, rig.nsensor) == (base.nu, base.ngeom, base.nsensor)
    for side in SIDES:
        assert rig.cam(side + "_wrist_rgb").bodyid[0] == rig.body(side + "_hand").id


def test_motion_in_texture_and_missing_evidence():
    image = np.zeros((320, 400), np.uint8)
    assert local_motion(image, image) is None
    image[50:110, 120:270] = np.random.default_rng(7).integers(
        0, 256, (60, 150), dtype=np.uint8
    )
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 3], [0, 1, -2]]), (400, 320))
    np.testing.assert_allclose(
        local_motion(image, shifted)["median_px"], [3, -2], atol=0.2
    )


def test_wrist_views_are_opt_in():
    for tool in mcp.TOOLS:
        schema = tool["inputSchema"]
        assert "wrist_rgb" not in schema["required"]
        assert schema["properties"]["wrist_rgb"]["default"] is False
    with pytest.raises(ValueError, match="wrist_rgb"):
        mcp.handle("panda_scan", {"wrist_rgb": "false"})
