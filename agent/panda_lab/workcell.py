"""Shared physical world for two articulated Panda robots."""

import subprocess
from pathlib import Path
from copy import deepcopy
from xml.etree import ElementTree as E
import numpy as np
import mujoco as mj
from agent.open_lab.world import garment, loose_cap
from agent.contact_lab.scenes import BASE

ROOT = Path(__file__).resolve().parents[2]
HOME = [0, -0.84, 0, -2.25, 0, 1.41, 0.785398]
SIDES = ("left", "right")


def add(parent, tag, **kw):
    return E.SubElement(parent, tag, kw)


def robot_xml(vac, *, wrist_rgb=False):
    panda = E.fromstring(subprocess.check_output([ROOT / "target/release/panda_model"]))
    tree = E.fromstring(BASE + "</worldbody></mujoco>")
    tree.insert(0, panda.find("compiler"))
    world = tree.find("worldbody")
    tree.find("asset").extend(panda.find("asset"))
    defaults = panda.find("default/default")
    defaults.find('default[@class="panda/collision"]/geom').attrib.update(
        contype="1", conaffinity="1", rgba="0 0 0 0"
    )
    tree.find("default").append(defaults)
    tree.find("visual/global").attrib.update(offwidth="1280", offheight="720")
    add(world, "camera", name="overhead", pos="0 0 .85", fovy="42")
    add(
        world,
        "light",
        pos="-.3 -.55 1.3",
        dir="0 .4 -1",
        diffuse=".45 .45 .45",
        castshadow="false",
    )
    if vac:
        # The shoe adheres via node proxies only. Contacting the same surface
        # through flex triangles as well caused duplicate, unstable constraints.
        world.find('geom[@name="bench"]').set("conaffinity", "5")
        defaults.find('default[@class="panda/collision"]/geom').set("conaffinity", "5")
    acts = add(tree, "actuator")
    sensors = add(tree, "sensor")
    for i, side in enumerate(SIDES):
        root = deepcopy(panda.find('worldbody/body[@name="link0"]'))
        root.set("pos", f"{(-1 if i == 0 else 1) * 0.52} 0 0")
        if i:
            root.set("quat", "0 0 0 1")
        for body in root.iter("body"):
            body.set("gravcomp", "1")
        for node in root.iter():
            if "name" in node.attrib:
                node.set("name", side + "_" + node.get("name"))
        hand = root.find(f'.//body[@name="{side}_hand"]')
        if wrist_rgb:
            # Hand-local mount. Look along -X,+Z toward the jaw gap at z=.110 m.
            add(
                hand,
                "camera",
                name=f"{side}_wrist_rgb",
                pos=".070 0 .025",
                xyaxes="0 1 0 .085 0 .070",
                fovy="69",
            )
        tip = hand.find("site")
        tip.set("pos", "0 0 .151" if vac else "0 0 .110")
        for k, j in enumerate(root.iter("joint")):
            name = j.get("name")
            if k < 7:
                force = "-87 87" if k < 4 else "-12 12"
                add(
                    acts,
                    "position",
                    joint=name,
                    kp=str([2600, 2900, 2250, 2100, 1200, 1100, 620][k]),
                    kv=str([108, 135, 85, 85, 38, 32, 19][k]),
                    forcerange=force,
                    name=name,
                )
            else:
                add(
                    acts,
                    "position",
                    joint=name,
                    kp="460",
                    kv="8",
                    forcerange="-12 12",
                    name=name,
                )
            add(sensors, "jointpos", joint=name)
        for finger in hand.findall("body"):
            pad = finger.find("geom[@name]")
            pad.attrib.update(
                size=".009 .004 .009",
                pos="0 .004 .0516",
                friction="2 .002 .0002",
                rgba=".05 .78 .71 1",
            )
            add(
                finger,
                "geom",
                type="box",
                size=".009 .005 .020",
                pos="0 .007 .023",
                rgba=".1 .15 .19 1",
                name=finger.get("name") + "_back",
            )
            add(
                finger,
                "site",
                name=pad.get("name"),
                type="box",
                size=".011 .006 .011",
                pos=pad.get("pos"),
                rgba="0 0 0 0",
            )
            add(sensors, "touch", site=pad.get("name"))
        add(sensors, "actuatorfrc", actuator=side + "_joint7")
        if vac:
            name = side + "_shoe"
            # A separate rigid body keeps adhesion and touch local to the sole.
            add(
                hand,
                "geom",
                name=side + "_adapter",
                type="cylinder",
                size=".008 .023",
                pos="0 0 .093",
                rgba=".3 .35 .38 1",
            )
            mount = add(hand, "body", name=side + "_vacuum", gravcomp="1")
            add(
                mount,
                "geom",
                type="cylinder",
                size=".022 .020",
                mass=".048",
                friction="2.1 .001 .0001",
                pos="0 0 .136",
                rgba=".9 .44 .1 1",
                contype="4",
                conaffinity="6",
                name=name,
            )
            add(
                mount,
                "site",
                type="box",
                size=".026 .026 .022",
                pos="0 0 .136",
                name=name,
                rgba="0 0 0 0",
            )
            add(sensors, "touch", site=name)
            add(acts, "adhesion", body=mount.get("name"), ctrlrange="0 1", gain="3.4")
        if vac:
            for geom in root.iter("geom"):
                if geom.get("name", "").endswith(("_back", "_pad")):
                    geom.set("conaffinity", "5")
        world.append(root)
    for side in SIDES:
        add(sensors, "force", site=side + "_ee_tip")
    # Only contacts on the instrumented link contribute to its touch reading.
    # Keep these channels after the per-arm gripper sensor groups.
    for side in SIDES:
        for k in range(1, 8):
            link = tree.find(f'.//body[@name="{side}_link{k}"]')
            tag = f"{side}_skin{k}"
            add(link, "site", name=tag, size=".55", rgba="0 0 0 0")
            add(sensors, "touch", site=tag)
        palm = tree.find(f'.//body[@name="{side}_hand"]')
        add(
            palm,
            "site",
            name=side + "_palm",
            pos="0 0 .025",
            type="box",
            size=".06 .13 .07",
            rgba="0 0 0 0",
        )
        add(sensors, "touch", site=side + "_palm")
    return tree


def eggs(r, tree, profile, moving=False):
    world = tree.find("worldbody")
    eq = add(tree, "equality")
    base = add(
        world, "body", pos=f"{r.uniform(-0.03, 0.03)} {r.uniform(-0.055, 0.055)} 0"
    )
    add(
        base,
        "geom",
        type="box",
        size=".164 .086 .004",
        rgba=".61 .49 .4 1",
        pos="0 0 .004",
    )
    if moving:
        # A motor-driven carriage. The free eggs move only via contact.
        add(base, "joint", type="slide", axis="1 0 0", name="carriage", damping="1")
        add(tree.find("actuator"), "velocity", joint="carriage", kv="80", name="drive")
    bx, by, _ = map(float, base.get("pos").split())
    # Split convex shells with an elastic seam. The material monitor is isolated
    # from the controller. A break disables the bond between the two halves.
    for n in range(6):
        x, y = (n % 3 - 1) * 0.105, (n // 3 - 0.5) * 0.087
        radius = r.uniform(0.018, 0.020) if not profile else r.uniform(0.021, 0.023)
        h = radius * r.uniform(1.28, 1.48)
        for t in np.arange(12) * np.pi / 6:
            add(
                base,
                "geom",
                type="sphere",
                size=".006",
                pos=f"{x + (radius + 0.004) * np.cos(t)} {y + (radius + 0.004) * np.sin(t)} .018",
                rgba=".68 .57 .51 1",
            )
        for half in range(2):
            name = f"shell{n}_{half}"
            pts = []
            for t in np.linspace(0, np.pi / 2, 7):
                for a in np.arange(20) * np.pi / 10:
                    pts.extend(
                        [
                            (1 if half else -1) * radius * np.sin(t),
                            radius * np.cos(t) * np.cos(a),
                            h * np.cos(t) * np.sin(a),
                        ]
                    )
            add(tree.find("asset"), "mesh", name=name, vertex=" ".join(map(str, pts)))
            body = add(world, "body", name=name, pos=f"{x + bx} {y + by} {h + 0.009}")
            add(body, "freejoint")
            add(
                body,
                "geom",
                type="mesh",
                mesh=name,
                mass=str(
                    0.5 * r.uniform(0.043, 0.054)
                    if not profile
                    else 0.5 * r.uniform(0.057, 0.078)
                ),
                rgba="1 .8 .51 1" if not profile else ".98 .93 .82 1",
            )
        add(
            eq,
            "weld",
            body1=f"shell{n}_0",
            body2=f"shell{n}_1",
            solref=".003 1",
            torquescale=".025",
        )
        # Halves only meet on their common seam.
    return tree


def bottle(r, tree, profile):
    props = E.fromstring("<props>" + loose_cap(r) + "</props>")
    jar = props[0]
    jar.insert(0, E.Element("freejoint"))
    jar[1].attrib.update(
        size=".033 .064" if not profile else ".029 .064",
        mass=".32",
        rgba=".14 .6 .82 1" if not profile else ".35 .77 .42 1",
    )
    jar[2].attrib.update(
        size=".033 .033 .024" if not profile else ".029 .029 .024", mass=".06"
    )
    if profile:
        for g in jar.findall("geom"):
            pos = list(map(float, g.get("pos").split()))
            pos[2] += 0.025
            g.set("pos", " ".join(map(str, pos)))
        add(
            jar,
            "geom",
            type="cylinder",
            size=".029 .013",
            pos="0 0 .013",
            mass=".1",
            rgba=".27 .65 .36 1",
        )
    # The cap generator uses degrees. Panda joint limits are in radians.
    for b in props.iter():
        if "euler" in b.attrib:
            b.set(
                "euler",
                " ".join(str(np.deg2rad(float(v))) for v in b.get("euler").split()),
            )
    tree.find("worldbody").extend(props)


def build(task, seed, profile, empty=False, *, wrist_rgb=False):
    r = np.random.default_rng(seed)
    vac = task == "shirt"
    cloth = vac or task in ("pinch_shirt", "pinch_towel")
    tree = robot_xml(vac, wrist_rgb=wrist_rgb)
    if task == "bottle":
        # Offset bench mount to leave room behind the wrist during a side grasp.
        tree.find('worldbody/body[@name="right_link0"]').set("pos", ".56 .405 0")
    if cloth:
        for i, side in enumerate(SIDES):
            tree.find(f'worldbody/body[@name="{side}_link0"]').set(
                "pos", f"{(-1 if i == 0 else 1) * 0.565} 0 0"
            )
    if not empty:
        if task in ("egg", "conveyor"):
            eggs(r, tree, profile, task == "conveyor")
        elif task == "bottle":
            bottle(r, tree, profile)
        elif cloth:
            g = E.fromstring(garment(r))
            if task == "pinch_shirt":
                from .garments import tailor

                tailor(g, r)
            if task == "pinch_towel":
                # Cut a rectangular blank from the garment mesh. Re-index all
                # triangles without anchoring a single vertex to the gripper.
                xyz = np.fromstring(g.get("point"), sep=" ").reshape(-1, 3)
                tri = np.fromstring(g.get("element"), sep=" ", dtype=int).reshape(-1, 3)
                keep = np.abs(xyz[:, 0]) <= 0.113
                indices = np.cumsum(keep) - 1
                tri = indices[tri[keep[tri].all(axis=1)]]
                xyz = xyz[keep]
                xyz[:, 1] = np.rint(xyz[:, 1] / 0.03 + 0.01) * 0.03
                xyz *= np.array([r.uniform(0.93, 1.09), r.uniform(0.84, 0.98), 1.0])
                g.attrib.update(
                    point=" ".join(map(str, xyz.ravel())),
                    element=" ".join(map(str, tri.ravel())),
                    mass=".065",
                    rgba=".41 .80 .45 1",
                )
            if profile:
                xyz = np.fromstring(g.get("point"), sep=" ").reshape(-1, 3)
                xyz *= np.array([r.uniform(0.88, 0.98), r.uniform(0.89, 1.06), 1.0])
                g.attrib.update(
                    point=" ".join(map(str, xyz.ravel())),
                    rgba=".86 .32 .26 1",
                    mass=".098",
                )
            g.set(
                "euler",
                " ".join(str(np.deg2rad(float(v))) for v in g.get("euler").split()),
            )
            tree.find("worldbody").append(g)
            tree.find("option").attrib.update(
                solver="CG", iterations="24", tolerance="0.000001"
            )
        else:
            raise ValueError("unknown task")
    spec = mj.MjSpec.from_string(E.tostring(tree, encoding="unicode"))
    if vac:
        for b in spec.bodies:
            if b.name.startswith("fabric_"):
                b.add_geom(
                    type=mj.mjtGeom.mjGEOM_SPHERE,
                    size=[0.004, 0, 0],
                    mass=0,
                    contype=2,
                    conaffinity=4,
                    gap=0.0015,
                    rgba=[0, 0, 0, 0],
                )
    model = spec.compile()
    d = mj.MjData(model)
    for i in range(2):
        q = HOME + ([0.004] * 2 if vac else [0.036] * 2)
        d.qpos[i * 9 : i * 9 + 9] = q
        j = i * (9 + int(vac))
        d.ctrl[j : j + 9] = q
    if task == "conveyor" and not empty:
        d.ctrl[-1] = r.choice([-1.0, 1.0]) * r.uniform(0.005, 0.011)
    mj.mj_forward(model, d)
    return model, d
