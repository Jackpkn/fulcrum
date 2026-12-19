"""Regression checks for the simulated cap fixture, independent of the policy."""

import math
import pytest
from agent.panda_lab.oak import build_oak, mj
from agent.panda_lab.oak_thread import runout
from agent.panda_lab.workcell import ROOT
from agent.platforms.ycb_bottle import THREAD_LENGTH_M, THREAD_PITCH_M

pytestmark = pytest.mark.skipif(
    not (ROOT / "target/release/panda_model").exists(), reason="Build panda_model first"
)


def test_unmodified_oak_still_has_rigid_cap():
    m, _ = build_oak()
    assert m.geom("pepsi_cap_col").bodyid[0] == m.body("pepsi_bottle").id
    assert m.ntendon == 0


def test_turns_and_rise_required_and_released_cap_cannot_pass_through_shoulder():
    m, d = build_oak(threaded=True)
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 100
    full = 2 * math.pi * THREAD_LENGTH_M / THREAD_PITCH_M
    for angle, rise in (
        (0, THREAD_LENGTH_M),
        (full + 0.01, 0),
        (full - 0.1, THREAD_LENGTH_M),
    ):
        d.joint("cap_spin").qpos[0] = angle
        d.joint("cap_slide").qpos[0] = rise
        runout(m, d)
        assert m.tendon_stiffness[0] > 0
    d.joint("cap_spin").qpos[0] = full + 0.01
    runout(m, d)
    assert m.tendon_stiffness[0] == 0
    mj.mj_step(m, d, nstep=500)
    assert -0.001 < d.joint("cap_slide").qpos[0] < 0.003
