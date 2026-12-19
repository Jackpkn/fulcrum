import cv2
import numpy as np
import pytest
from agent.panda_lab.bottles import panel
from agent.panda_lab.cap_sensing import detect_cap


def scene(*centers):
    depth = np.full((480, 640), 1.25, np.float32)
    for center in centers:
        cv2.circle(depth, center, 21, 1.08, -1)
        cv2.circle(depth, center, 10, 1.025, -1)
    return depth


def test_camera_projection():
    np.testing.assert_allclose(
        detect_cap(scene((373, 191)), 1.25, 600),
        [53.5 * 1.025 / 600, 48.5 * 1.025 / 600, 0.225],
        atol=1e-6,
    )


@pytest.mark.parametrize("centers", [(), ((140, 150), (340, 190))])
def test_refuse_missing_or_ambiguous_cap(centers):
    with pytest.raises(RuntimeError, match="Expected one cap"):
        detect_cap(scene(*centers), 1.25, 600)


def test_panel():
    cases = list(panel(7))
    assert cases == list(panel(7)) and cases != list(panel(8))
    assert len({(b.kind, b.travel) for b in cases}) == 9
