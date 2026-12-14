"""Primitive bottle with a threaded screw cap (`open_bottle` scene task).

Simulation model, stated plainly:
  - The bottle is a primitive cylinder (body + neck), NOT a YCB scan. The YCB mustard bottle's cap is
    fused into its mesh, so a separate movable cap body cannot be cut from it cleanly.
  - The cap is a child body of the bottle with four joints: two locked lateral slides (range 0, reopened
    on separation), a vertical hinge `cap_spin` (the turn about the bottle axis, with Coulomb thread
    friction `frictionloss`, off while the cap is off the neck) and a vertical slide `cap_slide` (the axial
    travel, range 0..thread length).
  - The thread is a MuJoCo fixed tendon `L = slide - pitch/(2 pi) * spin` with a stiff spring holding L at
    the seat offset, so one full turn raises the cap by the thread pitch (the spring's residual under the
    cap's axial load is what shortens the rise; it is a few percent at the press forces used). The seat
    angle is randomised per episode and sets the spring length.
  - The thread is engaged while the cap has not turned past the thread's runout (thread length over the
    slope from the seat) plus the half turn that climbs the start's ramp back onto the crest. Past it the cap
    separates: the spring is switched off and the lateral and axial
    limits are opened. From then on the cap is a free vertical-axis body (it cannot tilt, so a cap carried in
    one hand stays parallel to the bottle the other hand holds), which is the stated limitation of this model.
  - Re-engagement (closing): a free cap brought down coaxially over the neck (within the skirt's radial play,
    `CAPTURE_RADIUS_M`) comes to rest on the thread crest: its thread ridge sits on the neck's ridge, half a
    pitch above the engaged position (`CREST_M`, a symmetric thread form). It rides there until its turn
    crosses the neck's thread start (either direction); then the thread engages there and the cap drops by
    the crest height (the "click"). A cap lifted clear of the crest is free again.
  - Seat: an engaged cap screwed fully down stops rigidly (its top lands on the neck lip): the turn joint gets a
    hard lower limit at the seat angle, so further tightening is resisted by the grip, not the thread spring.
  - Thread torque is constant (Coulomb friction), independent of axial load.
  - The seat support is a soft joint limit (MuJoCo's default impedance); the cap sinks by about a millimetre
    under a 10 N press. Both are solver approximations, not physical thread losses.
  - Bottle base: the contact's torsional coefficient is the effective radius of a uniform disc on a
    surface with sliding friction 1.0, i.e. 2/3 of the body radius. Preload raises the normal force and
    therefore the base friction torque, as in a real bottle standing on a table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

BOTTLE_YCB_ID = "bottle_primitive"

BODY_RADIUS_M = 0.032
BODY_HEIGHT_M = 0.19
NECK_RADIUS_M = 0.018
NECK_HEIGHT_M = 0.02
CAP_RADIUS_M = 0.020
CAP_HEIGHT_M = 0.030
BODY_MASS_KG = 0.42
CAP_MASS_KG = 0.03
THREAD_PITCH_M = 0.004
THREAD_LENGTH_M = 0.012
THREAD_FRICTION_NM = 0.20  # Coulomb thread torque; a reachable preload (the controller limits the press) holds it
THREAD_STIFFNESS_N_PER_M = 20000.0  # thread spring: sags F/K (0.5 mm at a 10 N press); omega dt < 2 at 2 ms
THREAD_ARMATURE_KG_M2 = 0.005  # the cap's own inertia (~6e-6) is too small for the solver to hold the thread friction
THREAD_DAMPING_NS_PER_M = 5.0  # explicit damping: c dt / m must stay below 2 at the 2 ms step
TABLE_SLIDING_MU = 1.0  # sliding friction of the table and of the bottle base (also the skill's assumption)
BASE_TORSIONAL_M = 2.0 / 3.0 * BODY_RADIUS_M  # uniform-disc effective radius, stored as MuJoCo's torsional coef

SEAT_Z_M = BODY_HEIGHT_M + NECK_HEIGHT_M
TABLE_Z_M = 0.80  # table surface height of the YCB scene (robosuite TableArena offset)
LATERAL_LOCK_M = 0.0005  # the cap is held laterally to 0.5 mm until it separates (MuJoCo needs range[0] < range[1])
CAP_TOP_M = SEAT_Z_M + CAP_HEIGHT_M
# Perception workspace top for this scene: the bottle's top plus a 10 cm margin (the table profile tops out at 0.99 m).
BOTTLE_WORKSPACE_TOP_M = 0.80 + CAP_TOP_M + 0.10
THREAD_SLOPE_M_PER_RAD = THREAD_PITCH_M / (2.0 * math.pi)
# Turn from the seat to the runout, where the cap leaves the thread.
THREAD_RUNOUT_RAD = THREAD_LENGTH_M / THREAD_SLOPE_M_PER_RAD
# Unengaged, the cap's thread ridge rests on the neck's ridge: a symmetric thread form lifts it half a pitch.
CREST_M = 0.5 * THREAD_PITCH_M
# The cap's skirt centres it on the neck when it comes down within the skirt's radial play over the neck, plus
# the neck lip's rounding (taken as the thread's crest height): a pressed cap landing on the round slides off it
# onto the axis.
CAPTURE_RADIUS_M = CAP_RADIUS_M - NECK_RADIUS_M + CREST_M
# Upper bound for the turn joint's range once it has a seat stop (it never limits a real number of turns).
SPIN_FREE_RAD = 1.0e3
JOINT_PREFIX = "cap"


@dataclass(frozen=True)
class BottleAsset:
    """Geometry of the primitive bottle with the same fields the YCB loader exposes (origin at the base)."""

    ycb_id: str = BOTTLE_YCB_ID
    aabb_min: tuple[float, float, float] = (-BODY_RADIUS_M, -BODY_RADIUS_M, 0.0)
    aabb_max: tuple[float, float, float] = (BODY_RADIUS_M, BODY_RADIUS_M, CAP_TOP_M)
    footprint_radius_m: float = BODY_RADIUS_M


def bottle_asset() -> BottleAsset:
    return BottleAsset()


def thread_tendon_element(prefix: str) -> ET.Element:
    """The thread as a fixed tendon `L = slide - pitch/(2 pi) * spin`, held at zero by a spring.

    The spring is an explicit force (stiffness times length error), so the thread can carry the cap's
    axial load: its capacity is `THREAD_STIFFNESS_N_PER_M` times the thread's residual, not a solver
    impedance. Robosuite drops `<tendon>` from object files, so the caller adds this element to the
    merged model with the object's name prefix on the joints. The spring length is the seat offset,
    set at reset (`tendon_lengthspring`). Separation sets the stiffness to zero.
    """
    tendon = ET.Element(
        "fixed",
        attrib={
            "name": f"{prefix}{JOINT_PREFIX}_thread",
            "stiffness": f"{THREAD_STIFFNESS_N_PER_M:.1f}",
            "damping": f"{THREAD_DAMPING_NS_PER_M:.1f}",
            "springlength": "0",
        },
    )
    ET.SubElement(tendon, "joint", attrib={"joint": f"{prefix}{JOINT_PREFIX}_slide", "coef": "1"})
    ET.SubElement(tendon, "joint", attrib={"joint": f"{prefix}{JOINT_PREFIX}_spin", "coef": f"{-THREAD_SLOPE_M_PER_RAD:.9f}"})
    return tendon


def write_bottle_xml(out_dir: Path) -> Path:
    """Write the `MujocoXMLObject` wrapper for the primitive bottle (same layout as the YCB scans)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "fulcrum_bottle_primitive.xml"
    r, h = BODY_RADIUS_M, BODY_HEIGHT_M
    nr, nh = NECK_RADIUS_M, NECK_HEIGHT_M
    cr, ch = CAP_RADIUS_M, CAP_HEIGHT_M
    xml = f"""<mujoco model="fulcrum_bottle_primitive">
  <worldbody>
    <body>
      <body name="object">
        <geom name="body" group="0" type="cylinder" size="{r:.5f} {h / 2:.5f}" pos="0 0 {h / 2:.5f}" mass="{BODY_MASS_KG}" friction="{TABLE_SLIDING_MU} {BASE_TORSIONAL_M:.5f} 0.0002" condim="4" rgba="0.2 0.5 0.8 1"/>
        <geom name="body_visual" group="1" contype="0" conaffinity="0" mass="0" type="cylinder" size="{r:.5f} {h / 2:.5f}" pos="0 0 {h / 2:.5f}" rgba="0.2 0.5 0.8 1"/>
        <geom name="neck" group="0" type="cylinder" size="{nr:.5f} {nh / 2:.5f}" pos="0 0 {h + nh / 2:.5f}" mass="0.01" friction="0.8 0.006 0.0002" condim="4" rgba="0.2 0.5 0.8 1"/>
        <geom name="neck_visual" group="1" contype="0" conaffinity="0" mass="0" type="cylinder" size="{nr:.5f} {nh / 2:.5f}" pos="0 0 {h + nh / 2:.5f}" rgba="0.2 0.5 0.8 1"/>
        <body name="{JOINT_PREFIX}" pos="0 0 {SEAT_Z_M:.5f}">
          <joint name="{JOINT_PREFIX}_x" type="slide" axis="1 0 0" range="-{LATERAL_LOCK_M:.4f} {LATERAL_LOCK_M:.4f}" limited="true"/>
          <joint name="{JOINT_PREFIX}_y" type="slide" axis="0 1 0" range="-{LATERAL_LOCK_M:.4f} {LATERAL_LOCK_M:.4f}" limited="true"/>
          <joint name="{JOINT_PREFIX}_spin" type="hinge" axis="0 0 1" frictionloss="{THREAD_FRICTION_NM}" damping="0.01" armature="{THREAD_ARMATURE_KG_M2}"/>
          <joint name="{JOINT_PREFIX}_slide" type="slide" axis="0 0 1" range="0 {THREAD_LENGTH_M:.5f}" limited="true" solreflimit="0.004 1"/>
          <geom name="cap_shell" group="0" type="cylinder" size="{cr:.5f} {ch / 2:.5f}" pos="0 0 {ch / 2:.5f}" mass="{CAP_MASS_KG}" friction="1.0 0.008 0.0002" condim="4" rgba="0.9 0.9 0.9 1"/>
          <geom name="cap_visual" group="1" contype="0" conaffinity="0" mass="0" type="cylinder" size="{cr:.5f} {ch / 2:.5f}" pos="0 0 {ch / 2:.5f}" rgba="0.9 0.9 0.9 1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path
