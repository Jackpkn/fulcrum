"""Random tabletop scenes for teaching the eyes model: piles, containers, odd shapes, any light and camera.

Nothing here comes from the benchmark tasks. Every loose body is built around the centre of its bounding box,
so its position is the point the model has to find.
"""

import mujoco
import numpy as np

WIDTH, HEIGHT = 320, 240
MAX_THINGS = 18
THING, FIXTURE = 1, 2  # classes; 0 is everything else


def _nums(*values):
    return " ".join(f"{v:.5f}" for v in values)


def _geom(kind, size, pos=(0, 0, 0), euler=(0, 0, 0)):
    return dict(kind=kind, size=np.array(size, float), pos=np.array(pos, float), euler=euler)


def _ring(radius, wall, height, z, sides=12):
    out = []
    for i in range(sides):
        a = 2 * np.pi * i / sides
        chord = radius * np.tan(np.pi / sides) * 1.1
        out.append(_geom("box", (wall, chord, height / 2), (radius * np.cos(a), radius * np.sin(a), z), (0, 0, a)))
    return out


def _simple(r):
    kind = r.choice(["box", "box", "cylinder", "sphere", "capsule", "ellipsoid"])
    a, b, c = r.uniform(0.010, 0.045, 3)
    size = {"box": (a, b, c), "cylinder": (a, c), "sphere": (min(a, 0.035),), "capsule": (min(a, 0.02), c), "ellipsoid": (a, b, c)}
    return [_geom(kind, size[kind])]


def _plate_like(r):
    a, b = r.uniform(0.018, 0.05, 2)
    thin = r.uniform(0.004, 0.010)
    return [_geom("cylinder", (a, thin)) if r.random() < 0.5 else _geom("box", (a, b, thin))]


def _mug(r):
    radius, height = r.uniform(0.022, 0.042), r.uniform(0.03, 0.09)
    parts = [_geom("cylinder", (radius, 0.003), (0, 0, -height / 2)), *_ring(radius, 0.002, height, 0)]
    if r.random() < 0.6:
        h = height * 0.3
        parts += [_geom("box", (0.004, 0.004, h), (radius + 0.02, 0, 0))]
        parts += [_geom("box", (0.010, 0.004, 0.004), (radius + 0.01, 0, s * h)) for s in (-1, 1)]
    return parts


def _long_tool(r):
    long, thick = r.uniform(0.05, 0.10), r.uniform(0.006, 0.012)
    parts = [_geom("box", (long, thick, thick)) if r.random() < 0.5 else _geom("cylinder", (thick, long), euler=(0, np.pi / 2, 0))]
    head = r.uniform(0.012, 0.03, 3)
    if r.random() < 0.7:
        parts.append(_geom("box", head, (long, 0, 0)))
    return parts


def _stepped(r):
    a, b = r.uniform(0.012, 0.03, 3), r.uniform(0.006, 0.02, 3)
    return [_geom("box", a), _geom("box", b, (r.uniform(-1, 1) * a[0], 0, a[2] + b[2]))]


SHAPES = (_simple, _simple, _simple, _plate_like, _mug, _long_tool, _stepped)


def _centred(parts):
    """Move the parts so that the middle of their common bounding box is the origin."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for p in parts:
        s = p["size"]
        half = {"box": s, "ellipsoid": s}.get(p["kind"])
        if half is None:
            half = np.full(3, s[0]) + np.array([0, 0, 0 if p["kind"] == "sphere" else s[-1]])
        if p["kind"] == "cylinder":
            half = np.array([s[0], s[0], s[1]])
        turn = np.zeros(9)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array(p["euler"], float), "xyz")
        mujoco.mju_quat2Mat(turn, quat)
        half = np.abs(turn.reshape(3, 3)) @ half
        lo, hi = np.minimum(lo, p["pos"] - half), np.maximum(hi, p["pos"] + half)
    for p in parts:
        p["pos"] = p["pos"] - (lo + hi) / 2
    return parts, float(np.linalg.norm(hi - lo) / 2)


def _material(r, name):
    rgb = _nums(*r.uniform(0.05, 1.0, 3))
    if r.random() < 0.6:
        return f'<material name="{name}" rgba="{rgb} 1" specular="{r.random():.2f}"/>'
    other, builtin = _nums(*r.uniform(0.05, 1.0, 3)), r.choice(["checker", "gradient", "flat"])
    return (
        f'<texture name="{name}" type="cube" builtin="{builtin}" rgb1="{rgb}" rgb2="{other}" width="64" height="64"'
        f' mark="random" markrgb="{other}" random="{r.uniform(0, 0.2):.2f}"/><material name="{name}" texture="{name}"/>'
    )


def _parts_xml(parts, material, extra=""):
    return "".join(
        f'<geom type="{p["kind"]}" size="{_nums(*p["size"])}" pos="{_nums(*p["pos"])}"'
        f' euler="{_nums(*p["euler"])}" material="{material}" {extra}/>'
        for p in parts
    )


def _container(r, name, xy):
    half, height, wall = r.uniform(0.05, 0.16, 2), r.uniform(0.012, 0.09), r.uniform(0.002, 0.006)
    parts = [_geom("box", (*half, 0.002), (0, 0, 0.002))]
    for s in (-1, 1):
        parts.append(_geom("box", (half[0] + wall, wall, height / 2), (0, s * half[1], height / 2)))
        parts.append(_geom("box", (wall, half[1], height / 2), (s * half[0], 0, height / 2)))
    turn = r.uniform(-np.pi, np.pi)
    xml = f'<body name="{name}" pos="{_nums(*xy, 0)}" euler="0 0 {turn:.4f}">{_parts_xml(parts, name)}</body>'
    return xml, half


def _arm(r):
    """Something like a robot arm reaching in from the side with a two-finger hand: it is neither thing nor container."""
    hand = np.array([*r.uniform(-0.25, 0.25, 2), r.uniform(0.03, 0.45)])
    away = r.uniform(-np.pi, np.pi)
    side = np.array([np.cos(away), np.sin(away), 0])
    joints = [hand + [0, 0, 0.06], hand + [0, 0, r.uniform(0.14, 0.25)]]
    for _ in range(r.integers(1, 4)):
        joints.append(joints[-1] + side * r.uniform(0.1, 0.3) + [*r.uniform(-0.1, 0.1, 2), r.uniform(-0.05, 0.3)])
    links = "".join(
        f'<geom type="{r.choice(["capsule", "cylinder"])}" size="{r.uniform(0.035, 0.07):.3f}"'
        f' fromto="{_nums(*a, *b)}" material="{r.choice(["arm", "joint"])}" contype="0" conaffinity="0"/>'
        for a, b in zip(joints, joints[1:])
    )
    open_m = r.uniform(0.005, 0.05)
    fingers = [_geom("box", (0.010, 0.008, 0.028), (0, s * (open_m + 0.008), 0)) for s in (-1, 1)]
    palm = _geom("box", (r.uniform(0.02, 0.04), r.uniform(0.07, 0.11), 0.03), (0, 0, 0.055))
    hand_xml = _parts_xml([palm, *fingers], "joint", 'contype="0" conaffinity="0"')
    return f'{links}<body name="arm" pos="{_nums(*hand)}" euler="0 0 {r.uniform(-np.pi, np.pi):.4f}">{hand_xml}</body>'


def _arm_materials(r):
    if r.random() < 0.5:
        grey = r.uniform(0.1, 1.0, 2)
        return "".join(f'<material name="{n}" rgba="{_nums(*np.full(3, g))} 1"/>' for n, g in zip(("arm", "joint"), grey))
    return _material(r, "arm") + _material(r, "joint")


def _tidy_spots(r, count):
    """Places in rows, as people lay things out."""
    gap = r.uniform(0.06, 0.14, 2)
    columns = int(r.integers(2, 7))
    turn = r.choice([0.0, r.uniform(-np.pi, np.pi)])
    grid = np.array([[i % columns, i // columns] for i in range(count)], float)
    grid = (grid - grid.mean(0)) * gap + r.normal(0, 0.006, (count, 2))
    c, s = np.cos(turn), np.sin(turn)
    return grid @ np.array([[c, s], [-s, c]]) + r.uniform(-0.1, 0.1, 2)


def build(r):
    """A settled scene. Returns (model, data, class of each geom, thing number of each geom)."""
    assets, bodies = [_material(r, "table")], []
    fixtures = []
    for i in range(r.choice([0, 1, 1, 2])):
        xy = r.uniform(-0.3, 0.3, 2) if i or r.random() < 0.4 else np.array([0.0, 0.0])
        xml, half = _container(r, f"fixture_{i}", xy)
        assets.append(_material(r, f"fixture_{i}"))
        bodies.append(xml)
        fixtures.append((xy, half))
    count = int(r.integers(2, MAX_THINGS + 1))
    pile, height = r.random() < 0.7, 0.03
    tidy = _tidy_spots(r, count) if r.random() < 0.35 else None
    alike = [SHAPES[k](r) for k in r.integers(len(SHAPES), size=2)] if r.random() < 0.3 else None
    for i in range(count):
        shape = alike[i % 2] if alike else SHAPES[r.integers(len(SHAPES))](r)
        parts, reach = _centred([dict(p) for p in shape])
        if fixtures and r.random() < 0.65:
            centre, half = fixtures[0]
            spread = np.maximum(half - 0.02, 0.01)
        else:
            centre, spread = np.zeros(2), np.full(2, 0.09 if pile else 0.26)
        xy = centre + r.uniform(-1, 1, 2) * spread
        if tidy is not None and not any(np.abs(tidy[i] - c).max() < h.max() + 0.05 for c, h in fixtures):
            xy, height = tidy[i], 0.0
        height += reach
        assets.append(_material(r, f"thing_{i}"))
        flat = f"0 0 {r.uniform(-np.pi, np.pi):.4f}"
        turn = flat if r.random() < 0.5 else _nums(*r.uniform(-np.pi, np.pi, 3))
        bodies.append(
            f'<body name="thing_{i}" pos="{_nums(*xy, height)}" euler="{turn}"><freejoint/>'
            + _parts_xml(parts, f"thing_{i}", 'density="400" friction="0.8 0.02 0.002" condim="4"')
            + "</body>"
        )
        height += reach * 0.6 if pile else 0.0
    if r.random() < 0.6:
        assets.append(_arm_materials(r))
        bodies.append(_arm(r))
    lamps = "".join(
        f'<light pos="{_nums(*(r.uniform(-1, 1, 2) * 1.2), r.uniform(0.8, 1.8))}" dir="{_nums(*r.uniform(-0.6, 0.6, 2), -1)}"'
        f' diffuse="{_nums(*np.full(3, r.uniform(0.2, 0.7)))}" castshadow="{"true" if r.random() < 0.8 else "false"}"/>'
        for _ in range(r.integers(1, 4))
    )
    ambient = _nums(*np.full(3, r.uniform(0.1, 0.45)))
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian" eulerseq="xyz"/><option timestep="0.004" integrator="implicitfast"/>'
        f'<visual><headlight ambient="{ambient}" diffuse="0.2 0.2 0.2"/>'
        f'<global offwidth="{WIDTH}" offheight="{HEIGHT}"/><map znear="0.02" zfar="6"/></visual>'
        f"<asset>{''.join(assets)}</asset><worldbody>{lamps}"
        f'<geom name="table" type="plane" size="2 2 0.1" material="table"/>{"".join(bodies)}</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, 500)
    kinds, numbers = np.zeros(model.ngeom, np.uint8), np.zeros(model.ngeom, np.uint8)
    for g in range(model.ngeom):
        name = model.body(model.geom_bodyid[g]).name
        if name.startswith("thing"):
            kinds[g], numbers[g] = THING, int(name.split("_")[1]) + 1
        elif name.startswith("fixture"):
            kinds[g] = FIXTURE
    return model, data, kinds, numbers


def random_camera(r):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*r.uniform(-0.2, 0.2, 2), 0.02]
    camera.distance = r.uniform(0.7, 1.6)
    camera.azimuth, camera.elevation = r.uniform(0, 360), -r.uniform(32, 88)
    return camera, float(r.uniform(42, 60))
