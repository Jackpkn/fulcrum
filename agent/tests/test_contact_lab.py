"""Headless checks for the simulation-only contact adapter."""

from pathlib import Path

import pytest

mj = pytest.importorskip("mujoco")
from agent.contact_lab.evaluation import score  # noqa: E402
from agent.contact_lab.runner import run  # noqa: E402
from agent.contact_lab.simulation import Lab  # noqa: E402
from agent.mcp_server import handle_rpc  # noqa: E402

native = pytest.mark.skipif(
    not Path("target/release/contact_controller").is_file(),
    reason="build contact_controller first",
)


def test_tools():
    result = handle_rpc(None, dict(method="tools/list", id=0))
    assert {"contact_view", "contact_run"} <= {
        t["name"] for t in result["result"]["tools"]
    }


@pytest.mark.parametrize("task", ["shirt", "cloth"])
def test_flat_fabric_cannot_pass(task):
    lab = Lab(task)
    lab.d.eq_active[:2] = False
    assert not score(lab, [dict(phase="settled", loads=[0.0, 0.0])], {})["success"]


def test_release_without_turn_fails():
    assert not score(
        Lab("bottle"), [dict(phase="released", loads=[0.0, 0.0], torque=0.0)], {}
    )["success"]


@native
@pytest.mark.parametrize("mass", [0.045, 0.058, 0.076])
def test_weigh_without_mass_input(mass):
    lab = Lab("egg")
    egg = lab.m.body("egg")
    egg.inertia[:] *= mass / egg.mass[0]
    egg.mass[0] = mass
    mj.mj_setConst(lab.m, lab.d)
    mj.mj_forward(lab.m, lab.d)
    result = run(lab, 0.1, 0.72)
    assert result["success"]
    assert result["estimated_mass_g"] == pytest.approx(mass * 1000, abs=0.25)


@native
def test_low_friction_drops_egg():
    lab = Lab("egg")
    lab.m.geom_friction[:] = [0.03, 0.00001, 0.00001]
    assert not run(lab, 0.1, 0.72)["success"]


@native
def test_cap_and_jam():
    assert run(Lab("bottle"), 6.35, 1.2)["success"]
    lab = Lab("bottle")
    lab.m.dof_frictionloss[lab.m.joint("spin").dofadr[0]] = 1.0
    assert not run(lab, 6.35, 1.2)["success"]
