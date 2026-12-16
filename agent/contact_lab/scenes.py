"""MuJoCo fixtures. SI units. No replay trajectories or object pose writes."""

import mujoco as mj

BASE = """
<mujoco>
<option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="10" iterations="50"/>
<visual><global offwidth="960" offheight="640"/><quality shadowsize="2048"/></visual>
<default><geom friction="1.3 .001 .0001" solref=".004 1" condim="4"/></default>
<asset>
<texture type="2d" name="grid" builtin="checker" width="256" height="256" rgb1=".17 .23 .29" rgb2=".20 .26 .32"/>
<material name="bench" texture="grid" texrepeat="16 16" texuniform="true"/>
</asset>
<worldbody>
<light pos=".25 -.3 .85" dir="-.25 .3 -.85" diffuse=".82 .82 .82"/>
<geom name="bench" type="plane" size="1 1 .05" material="bench"/>
"""
DARK = ".09 .16 .21 1"
MINT = ".1 .84 .72 1"


def pads(z, radius):
    frame = f'''<body name="wrist" pos="0 0 {z}" gravcomp="1">
    <joint name="lift" type="slide" axis="0 0 1"/>
    <joint name="yaw" axis="0 0 1"/>
    <geom type="box" size=".072 .013 .009" pos="0 0 .067" rgba="{DARK}" mass=".15"/>
    <geom type="cylinder" size=".015 .05" pos="0 0 .126" rgba=".56 .65 .72 1" mass=".12"/>'''
    for sign, name in [(-1, "left"), (1, "right")]:
        frame += f'''<body pos="{sign * (radius + 0.028)} 0 0" gravcomp="1">
        <joint name="{name}" type="slide" axis="{-sign} 0 0"/>
        <geom type="box" size=".006 .012 .029" pos="{sign * 0.004} 0 .03" rgba="{DARK}" mass=".04"/>
        <geom name="{name}" type="box" size=".006 .014 .009" friction="2 .002 .0001" rgba="{MINT}" mass=".02"/>
        </body>'''
    return frame + "</body>"


def egg():
    return (
        pads(0.031, 0.022)
        + """
    <body name="egg" pos="0 0 .031"><freejoint/>
    <geom type="ellipsoid" size=".022 .022 .031" rgba="1 .77 .48 1" mass=".058"/>
    </body>""",
        "",
    )


def bottle():
    # A pre-engaged helical guide constrains translation. Only pad friction drives rotation.
    body = (
        pads(0.197, 0.019)
        + """
    <geom type="cylinder" size=".041 .069" pos="0 0 .069" rgba=".13 .55 .75 1"/>
    <geom type="cylinder" size=".0415 .024" pos="0 0 .07" rgba=".8 .94 .94 1"/>
    <geom type="ellipsoid" size=".041 .041 .031" pos="0 0 .136" rgba=".13 .55 .75 1"/>
    <geom type="cylinder" size=".014 .012" pos="0 0 .163" rgba=".76 .89 .95 1"/>
    <geom type="cylinder" size=".013 .009" pos="0 0 .181" rgba=".73 .89 .96 1" contype="0" conaffinity="0"/>
    <body name="cap" pos="0 0 .197">
    <joint name="spin" armature=".00008" axis="0 0 -1" range="0 360" frictionloss=".004" damping=".001" solreflimit=".003 1"/>
    <joint name="drop" type="slide" axis="0 0 1"/>
    <geom type="cylinder" size=".019 .011" mass=".025" rgba=".98 .41 .095 1"/>
    <geom type="box" size=".001 .009 .0006" pos="0 -.009 .011" rgba="1 1 1 1" contype="0" conaffinity="0"/>
    </body>"""
    )
    return (
        body,
        '<equality><joint joint1="drop" joint2="spin" solimp=".9999 .9999 .001" polycoef="0 -.00159 0 0 0" solref=".003 1"/></equality>',
    )


def shirt_mesh():
    """Keep torso indices stable. Attach two triangulated sleeves at the shoulders."""
    points = [(x, y) for x in range(-5, 6) for y in range(-7, 8)]
    points += [(x, y) for x in (-8, -7, -6, 6, 7, 8) for y in range(3, 8)]
    ids = {v: i for i, v in enumerate(points)}
    triangles = []
    for (x, y), i in ids.items():
        corners = [(x + 1, y), (x + 1, y + 1), (x, y + 1)]
        if all(c in ids for c in corners):
            a, b, c = (ids[k] for k in corners)
            triangles.extend((i, a, b, i, b, c))
    xyz = " ".join(
        f"{x * 0.024} {y * 0.024 - (0.016 if abs(x) < 2 and y == 7 else 0)} 0"
        for x, y in points
    )
    return f'type="direct" point="{xyz}" element="{" ".join(map(str, triangles))}"'


def cloth(shirt=False):
    body = """<flexcomp name="towel" type="grid" count="11 15 1" spacing=".024 .024 .024" pos="0 0 .004" dim="2" radius=".003" mass=".11" rgba=".97 .38 .14 1">
    <contact selfcollide="auto" friction="1.1 .005 .001"/>
    <edge equality="true" damping=".02"/>
    </flexcomp>"""
    if shirt:
        body = body.replace(
            'type="grid" count="11 15 1" spacing=".024 .024 .024"', shirt_mesh()
        ).replace(".97 .38 .14", ".23 .72 .98")
    pairs = ""
    for i, x in [(0, -0.12), (150, 0.12)]:
        body += f'''<body name="hand{i}" mocap="true" pos="{x} -.168 .004">
        <geom type="box" pos="0 0 .027" size=".012 .009 .017" rgba="{DARK}" contype="0" conaffinity="0"/>
        <geom type="box" pos="0 0 .006" size=".009 .007 .006" rgba="{MINT}" contype="0" conaffinity="0"/>
        </body>'''
        pairs += f'<connect name="clip{i}" body1="hand{i}" body2="towel_{i}" anchor="0 0 0" solref=".004 1"/>'
    return body, "<equality>" + pairs + "</equality>"


def build(task):
    body, constraints = {
        "egg": egg,
        "bottle": bottle,
        "cloth": cloth,
        "shirt": lambda: cloth(True),
    }[task]()
    drives = ""
    if task not in ("cloth", "shirt"):
        drives = """<actuator>
        <position joint="lift" kp="1100" kv="42"/>
        <position joint="yaw" kp=".55" kv=".025"/>
        <position joint="left" kp="450" kv="9"/>
        <position joint="right" kp="450" kv="9"/>
        </actuator>"""
    return mj.MjModel.from_xml_string(
        BASE + body + "</worldbody>" + constraints + drives + "</mujoco>"
    )
