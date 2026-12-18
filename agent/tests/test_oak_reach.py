"""Exercise real paired IK and arm collision preview without a graphics context."""

import numpy as np
import pytest
from agent.panda_lab.oak import build_oak
from agent.panda_lab.bridge import Preview, sample
from agent.panda_lab.workcell import ROOT, SIDES
from scripts.panda.oak_reach import plan


@pytest.mark.skipif(
    not all(
        (ROOT / "target/release" / name).exists()
        for name in ("panda_model", "panda_reach")
    ),
    reason="Build the release Panda binaries first",
)
def test_pair_reach_and_wrist_conflict():
    m, d = build_oak()
    assert m.nu == 18 and m.nq == 18 + 6 * 7
    preview = Preview("oak", np.full((480, 640), 0.85))
    q = sample(d)["q"]
    target = [d.site(s + "_ee_tip").xpos.copy() for s in SIDES]
    for p in target:
        p[2] -= 0.12
    path, fault = plan(preview, q, np.asarray(target).tolist(), 0)
    assert path and not fault
    assert all(np.ptp(np.array(path)[:, i], axis=0).max() > 0.02 for i in range(2))
    path, fault = plan(preview, q, [[0.0, 0.0, 0.23]] * 2, 0)
    assert not path and "left_" in fault and "right_" in fault


def test_open_finger_clearance_moves_destination_past_obstacle():
    from scripts.panda.oak_cup import select_destination, HEIGHT, F

    depth = np.full((480, 640), HEIGHT)
    anchor = np.array([-0.10, 0, 0.08])
    grip = np.array([0, -0.05, 0])
    first = select_destination(depth, anchor, grip)
    depth[round(239.5 + 0.09 * F / 1.15), round(319.5 + first[0] * F / 1.15)] = 1.15
    second = select_destination(depth, anchor, grip)
    assert second[0] > first[0] + 0.025
    assert second[1] == anchor[1]
    with pytest.raises(RuntimeError, match="No visible"):
        select_destination(np.full_like(depth, 1.0), anchor, grip)
