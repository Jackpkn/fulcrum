"""Randomized MuJoCo scene generation. The policy process cannot access this state."""

import numpy as np
import mujoco as mj
from agent.contact_lab.scenes import BASE, DARK, MINT


def effector(i, vacuum, profile):
    home = (-0.31 if i == 0 else 0.31, 0, 0.265)
    mass = 0.18 if profile == 0 else 0.29
    robot = f'<body name="hand{i}" gravcomp="1" pos="0 0 0">'
    # Slides use absolute home readings in the sensor frame.
    motors = ""
    sensors = ""
    for k, (axis, ref) in enumerate(zip(["1 0 0", "0 1 0", "0 0 1"], home)):
        n = f"a{i}_{k}"
        robot += f'<joint name="{n}" type="slide" axis="{axis}"/>'
        motors += f'<position name="{n}" joint="{n}" kp="2400" kv="48"/>'
        sensors += f'<jointpos joint="{n}"/>'
    robot += f'<geom type="cylinder" size=".009 .065" pos="0 0 .101" mass="{mass}" rgba=".54 .69 .8 1"/>'
    if vacuum:
        robot += f'<geom type="cylinder" size=".014 .017" pos="0 0 .024" rgba="{DARK}" mass=".02"/><geom type="box" size=".019 .019 .005" contype="4" conaffinity="2" rgba="{MINT}" mass=".02"/><site name="sole{i}" type="box" size=".021 .021 .008" rgba="0 0 0 0"/>'
        motors += f'<adhesion body="hand{i}" ctrlrange="0 1" gain="2"/>'
        sensors += f'<touch site="sole{i}"/>'
    else:
        robot += f'<joint name="yaw" axis="0 0 1"/><geom type="box" pos="0 0 .054" size=".059 .012 .009" rgba="{DARK}" mass=".075"/>'
        motors += '<position name="yaw" joint="yaw" kp="1.3" kv=".055"/>'
        sensors += '<jointpos joint="yaw"/>'
        for sign, n in [(-1, "p"), (1, "q")]:
            robot += f'''<body pos="{sign * 0.045} 0 0" gravcomp="1">
            <joint name="{n}" type="slide" axis="{-sign} 0 0"/>
            <geom type="box" pos="{sign * 0.003} 0 .028" size=".004 .009 .019" mass=".022" rgba="{DARK}"/>
            <geom type="box" size=".005 .011 .008" mass=".02" rgba="{MINT}" friction="2 .001 .0001"/>
            <site name="{n}" type="box" size=".007 .012 .009" rgba="0 0 0 0"/></body>'''
            motors += f'<position joint="{n}" kp="380" kv="8"/>'
            sensors += f'<jointpos joint="{n}"/><touch site="{n}"/>'
        sensors += '<actuatorfrc actuator="a0_2"/><actuatorfrc actuator="yaw"/>'
    return robot + "</body>", motors, sensors, home


def carton(r):
    x, y = r.uniform(-0.08, 0.08, 2)
    w = r.uniform(0.069, 0.081)
    body = f'<body pos="{x} {y} 0"><geom type="box" pos="0 0 .004" size="{1.55 * w} {1.05 * w} .004" rgba=".53 .45 .37 1"/>'
    eggs = ""
    for i in range(6):
        a, b = (i % 3 - 1) * w, (i // 3 - 0.5) * w
        for theta in np.arange(8) * np.pi / 4:
            body += f'<geom type="sphere" size=".006" pos="{a + 0.026 * np.cos(theta)} {b + 0.026 * np.sin(theta)} .012" rgba=".64 .55 .48 1"/>'
        radius = r.uniform(0.020, 0.023)
        eggs += f'<body pos="{x + a} {y + b} .041"><freejoint/><geom type="ellipsoid" size="{radius} {radius} .031" rgba="1 .79 .53 1" mass="{r.uniform(0.046, 0.076)}"/></body>'
    return body + "</body>" + eggs


def loose_cap(r):
    x, y = r.uniform(0.045, 0.17), r.uniform(-0.10, 0.1)
    a, b = r.uniform(-0.18, -0.06), r.uniform(-0.11, 0.11)
    # Physical twist fit. Helices are discrete colliders, no constraints or pose snapping.
    s = f'''<body pos="{x} {y} 0"><geom type="cylinder" size=".04 .064" pos="0 0 .064" rgba=".1 .56 .8 1"/>
    <geom type="ellipsoid" size=".04 .04 .024" pos="0 0 .126" rgba=".1 .56 .8 1"/>
    <geom type="cylinder" size=".013 .019" pos="0 0 .153" rgba=".78 .87 .97 1"/>'''

    def helix(rad, z):
        return "".join(
            f'<geom type="sphere" size=".00125" pos="{rad * np.cos(t)} {rad * np.sin(t)} {z + t * 0.009 / (2 * np.pi)}" friction=".32 .0001 .00001" rgba=".98 .8 .48 1" mass=".00001"/>'
            for t in np.arange(44) * np.pi / 18
        )

    s += (
        helix(0.014, 0.157)
        + f'''</body><body pos="{a} {b} .013" euler="0 0 {r.uniform(0, 360)}"><freejoint/>
    <geom type="cylinder" size=".021 .002" pos="0 0 .010" mass=".009" rgba=".98 .35 .09 1"/>'''
    )
    for t in np.arange(24) * np.pi / 12:
        s += f'<geom type="box" size=".002 .00255 .010" pos="{0.0185 * np.cos(t)} {0.0185 * np.sin(t)} -.002" euler="0 0 {np.degrees(t)}" rgba=".99 .43 .13 1" mass=".00075" friction=".5 .0003 .00001"/>'
    return s + helix(0.016, -0.007) + "</body>"


def garment(r):
    points = [(x, y) for x in range(-4, 5) for y in range(-5, 6)] + [
        (x, y) for x in (-7, -6, -5, 5, 6, 7) for y in range(2, 6)
    ]
    index = {p: i for i, p in enumerate(points)}
    tri = []
    for (x, y), i in index.items():
        corners = [(x + 1, y), (x + 1, y + 1), (x, y + 1)]
        if all(k in index for k in corners):
            a, b, c = [index[k] for k in corners]
            tri.extend([i, a, b, i, b, c])
    phase = r.uniform(0, 6)
    xyz = " ".join(
        f"{x * 0.028} {y * 0.03 - (0.015 if abs(x) < 2 and y == 5 else 0)} {0.015 * np.sin(1.34 * x + 0.71 * y + phase)}"
        for x, y in points
    )
    return f'''<flexcomp name="fabric" type="direct" point="{xyz}" element="{" ".join(map(str, tri))}" pos="{r.uniform(-0.048, 0.048)} {r.uniform(-0.04, 0.04)} .023" euler="0 0 {r.uniform(-27, 27)}" dim="2" radius=".004" mass=".082" rgba=".17 .65 .97 1">
    <contact selfcollide="auto" friction=".9 .001 .0001"/><edge equality="true" damping=".02"/></flexcomp>'''


def make(task, seed, profile):
    r = np.random.default_rng(seed)
    hands = [
        effector(i, task == "shirt", profile)
        for i in range(2 if task == "shirt" else 1)
    ]
    body, drives, sensors, homes = zip(*hands)
    props = {"carton": carton, "cap": loose_cap, "shirt": garment}[task](r)
    xml = BASE.replace(
        'timestep=".001"', 'timestep=".001" solver="CG" tolerance=".000001"'
    ).replace('iterations="50"', 'iterations="18"')
    if task != "shirt":
        xml = BASE
    xml += (
        '<camera name="overhead" pos="0 0 .85" fovy="42"/>'
        + "".join(body)
        + props
        + "</worldbody><actuator>"
        + "".join(drives)
        + "</actuator><sensor>"
        + "".join(sensors)
        + "</sensor></mujoco>"
    )
    spec = mj.MjSpec.from_string(xml)
    if task == "shirt":
        # Small collision proxies on the fabric let MuJoCo adhesion interact with the surface.
        for b in spec.bodies:
            if b.name.startswith("fabric_"):
                b.add_geom(
                    type=mj.mjtGeom.mjGEOM_SPHERE,
                    size=[0.004, 0, 0],
                    mass=0,
                    contype=2,
                    conaffinity=4,
                    rgba=[0, 0, 0, 0],
                )
    m = spec.compile()
    d = mj.MjData(m)
    for i, h in enumerate(homes):
        d.qpos[3 * i : 3 * i + 3] = h
        d.ctrl[4 * i : 4 * i + 3] = h
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=3000 if task == "carton" else 192)
    return m, d
