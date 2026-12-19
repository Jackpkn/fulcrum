"""Compose the unmodified oak scene with the calibrated Panda lab mounts."""

from xml.etree import ElementTree as ET
import mujoco as mj
from .workcell import HOME, ROOT, SIDES, robot_xml


def build_oak(*, threaded=False, bottle=None):
    directory = ROOT / "assets/oak_tabletop_scene"
    tree = ET.parse(directory / "model.xml").getroot()
    compiler = tree.find("compiler")
    for key in ("meshdir", "texturedir"):
        compiler.set(key, str(directory / compiler.get(key)))
    robot = robot_xml(False, wrist_rgb=True)
    for mesh in robot.findall("asset/mesh"):
        mesh.set(
            "file", str(ROOT / "assets/franka_emika_panda/assets" / mesh.get("file"))
        )
    tree.find("asset").extend(robot.find("asset"))
    tree.find("default").extend(robot.findall("default/default"))
    for tag in ("actuator", "sensor"):
        tree.append(robot.find(tag))
    world = tree.find("worldbody")
    for side in SIDES:
        world.append(robot.find(f'worldbody/body[@name="{side}_link0"]'))
    world.append(robot.find('worldbody/camera[@name="overhead"]'))
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="0 -1.77 1.32",
        xyaxes="1 0 0 0 .52 .854",
        fovy="39",
    )
    for geom in world.findall('.//geom[@class="collision"]'):
        geom.set("rgba", "0 0 0 0")
    tree.find("visual/quality").set("shadowsize", "1024")
    if threaded:
        from .oak_thread import attach

        attach(tree, bottle)
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    d = mj.MjData(m)
    for j in range(m.nu):
        q = HOME[j % 9] if j % 9 < 7 else 0.036
        d.qpos[m.jnt_qposadr[m.actuator_trnid[j, 0]]] = d.ctrl[j] = q
    mj.mj_forward(m, d)
    return m, d
