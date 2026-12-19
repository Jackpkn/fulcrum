import cv2
import numpy as np
import pytest
from agent.panda_lab.bottles import panel
from agent.panda_lab.cap_sensing import detect_cap, validate_recentered_cap


def scene(*centers, tilt_deg=0.0):
    depth = np.full((480, 640), 1.25, np.float32)
    yy, xx = np.ogrid[:480, :640]
    for cx, cy in centers:
        cv2.circle(depth, (cx, cy), 21, 1.08, -1)
        cap_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 10**2
        slope = np.broadcast_to(
            np.tan(np.radians(tilt_deg)) * ((xx - cx) * (1.025 / 600.0)),
            depth.shape,
        )
        depth[cap_mask] = (1.025 + slope)[cap_mask]
    return depth


def test_camera_projection():
    np.testing.assert_allclose(
        detect_cap(scene((373, 191)), 1.25, 600),
        [53.5 * 1.025 / 600, 48.5 * 1.025 / 600, 0.225],
        atol=1e-6,
    )


def test_detect_tilted_cap():
    pos = detect_cap(scene((320, 240), tilt_deg=7.5), 1.25, 600)
    np.testing.assert_allclose(pos[:2], [0.0, 0.0], atol=0.004)
    np.testing.assert_allclose(pos[2], 0.225, atol=0.005)


@pytest.mark.parametrize("centers", [(), ((140, 150), (340, 190))])
def test_refuse_missing_or_ambiguous_cap(centers):
    with pytest.raises(RuntimeError, match="Expected one cap"):
        detect_cap(scene(*centers), 1.25, 600)


def test_panel():
    cases = list(panel(7))
    assert cases == list(panel(7)) and cases != list(panel(8))
    assert len({(b.kind, b.travel) for b in cases}) == 9


def test_validate_recentered_cap():
    delta = validate_recentered_cap([-0.02, 0.26, 0.235], [-0.006, 0.271, 0.2354])
    assert delta[2] > 0.0
    with pytest.raises(RuntimeError, match="Cap missing"):
        validate_recentered_cap([-0.079, 0.216, 0.205], [-0.089, 0.210, 0.182])
