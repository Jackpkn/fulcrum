"""Optional hardware fixture for the fused oak cap. Physics only, never a policy input."""

from xml.etree import ElementTree as ET
from agent.platforms.ycb_bottle import (
    THREAD_ARMATURE_KG_M2,
    THREAD_FRICTION_NM,
    THREAD_LENGTH_M,
    THREAD_SLOPE_M_PER_RAD,
    thread_tendon_element,
    LATERAL_LOCK_M,
)


def attach(tree, bottle=None):
    body = tree.find('worldbody/body[@name="pepsi_bottle"]')
    from .bottles import configure

    seat = configure(tree, body, bottle) if bottle else 0.2125
    travel = bottle.travel if bottle else THREAD_LENGTH_M
    cap = ET.SubElement(body, "body", name="oak_cap", pos=f"0 0 {seat}")
    for suffix, axis in [("x", "1 0 0"), ("y", "0 1 0")]:
        ET.SubElement(
            cap,
            "joint",
            name="cap_" + suffix,
            type="slide",
            axis=axis,
            range=f"{-LATERAL_LOCK_M} {LATERAL_LOCK_M}",
            solreflimit=".004 1",
        )
    ET.SubElement(
        cap,
        "joint",
        name="cap_spin",
        type="hinge",
        axis="0 0 1",
        frictionloss=str(bottle.resistance if bottle else THREAD_FRICTION_NM),
        armature=str(THREAD_ARMATURE_KG_M2),
        damping=".01",
    )
    # Added slide inertia keeps the explicit tendon stable at the scene's 2 ms step.
    ET.SubElement(
        cap,
        "joint",
        name="cap_slide",
        type="slide",
        axis="0 0 1",
        range=f"0 {travel}",
        solreflimit=".004 1",
        armature=".03",
    )
    for name in ["pepsi_cap_vis", "pepsi_cap_col"]:
        g = body.find(f'geom[@name="{name}"]')
        body.remove(g)
        g.set("pos", "0 0 -.2125")
        cap.append(g)
    # Parent-child contacts are normally filtered. Explicit pairs keep a freed
    # cap from falling through the parent and the shoulder supports it at rest.
    contact = ET.SubElement(tree, "contact")
    for part in ("shoulder", "body", "base"):
        ET.SubElement(
            contact,
            "pair",
            geom1="pepsi_cap_col",
            geom2="pepsi_" + part + "_col",
            solref=".004 1",
            friction=".7 .7 .002 .0001 .0001",
        )
    ET.SubElement(tree, "tendon").append(thread_tendon_element(""))
    # Paint mark for reviewing actual cap rotation.
    ET.SubElement(
        cap,
        "geom",
        type="box",
        pos=".008 0 .0227",
        size=".007 .0015 .00025",
        rgba="1 .85 .15 1",
        mass="0",
        contype="0",
        conaffinity="0",
    )


def runout(m, d):
    if m.tendon_stiffness[0] == 0:
        return
    travel = m.joint("cap_slide").range[1]
    if (
        d.joint("cap_spin").qpos[0] * THREAD_SLOPE_M_PER_RAD >= travel
        and d.joint("cap_slide").qpos[0] >= travel - 0.0001
    ):
        m.tendon_stiffness[0] = m.tendon_damping[0] = 0
        for axis in ("x", "y", "slide"):
            m.joint("cap_" + axis).range[:] = [-0.6, 0.6]
        m.dof_frictionloss[m.joint("cap_spin").dofadr[0]] = 0
