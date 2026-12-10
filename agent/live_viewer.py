"""Live 60 FPS interactive 3D MuJoCo viewer mirroring Fulcrum's POSIX shared-memory blackboard.

Run on macOS via `mjpython`:
    /Users/pawankumar/Projects/teleop-lab/.venv/bin/mjpython -m agent.live_viewer \
        --shm-path /tmp/fulcrum_bus.shm --xml-path /tmp/fulcrum_scene.xml

Reads live 1 kHz arm joints, gripper width, and 60 Hz object poses directly from shared memory
(~26 us zero-copy read) with zero double-simulation.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import mujoco
import mujoco.viewer

from agent.shm_client import FulcrumShmClient


def _wait_for_files(shm_path: Path, xml_path: Path, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if shm_path.is_file() and xml_path.is_file():
            return
        time.sleep(0.05)
    raise FileNotFoundError(
        f"Timed out waiting for {shm_path} and {xml_path}. Start fulcrum_daemon first."
    )


def _resolve_joint_addrs(model: mujoco.MjModel) -> tuple[list[int], list[int], dict[str, int]]:
    """Auto-discover arm hinge joints (any DOF), finger slide joints, and free objects from mjModel."""
    arm_qpos: list[int] = []
    finger_qpos: list[int] = []
    free_qpos: dict[str, int] = {}
    for j in range(model.njnt):
        jtype = int(model.jnt_type[j])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        adr = int(model.jnt_qposadr[j])
        if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
            arm_qpos.append(adr)
        elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
            finger_qpos.append(adr)
        elif jtype == int(mujoco.mjtJoint.mjJNT_FREE) and jname.startswith("free_"):
            free_qpos[jname[len("free_") :]] = adr
    return arm_qpos, finger_qpos, free_qpos


def main() -> int:
    parser = argparse.ArgumentParser(description="Fulcrum live 60 FPS 3D viewer over POSIX SHM")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    parser.add_argument("--xml-path", default="/tmp/fulcrum_scene.xml")
    parser.add_argument("--fps", type=float, default=60.0)
    args = parser.parse_args()

    shm_path = Path(args.shm_path)
    xml_path = Path(args.xml_path)
    _wait_for_files(shm_path, xml_path)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    arm_qpos, finger_qpos, free_qpos = _resolve_joint_addrs(model)
    shm_inode = os.stat(shm_path).st_ino
    client = FulcrumShmClient(shm_path)

    frame_dt = 1.0 / max(10.0, args.fps)
    print(f"[fulcrum-viewer] live 3D window attached | shm={shm_path} | objects={list(free_qpos)}")

    try:
        with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.lookat[:] = [0.42, 0.02, 0.14]
            viewer.cam.distance = 1.08
            viewer.cam.azimuth = 142.0
            viewer.cam.elevation = -28.0

            while viewer.is_running():
                t0 = time.monotonic()
                if shm_path.is_file():
                    cur_inode = os.stat(shm_path).st_ino
                    if cur_inode != shm_inode:
                        client.close()
                        client = FulcrumShmClient(shm_path)
                        shm_inode = cur_inode

                world = client.observe_world()
                telem = world["telemetry"]
                q = telem.get("q", [])
                for i, adr in enumerate(arm_qpos):
                    if i < len(q):
                        data.qpos[adr] = q[i]
                half_w = max(0.0, min(0.04, 0.5 * float(telem.get("jaw_width_m", 0.0))))
                for adr in finger_qpos:
                    data.qpos[adr] = half_w

                for obj in world["objects"]:
                    adr = free_qpos.get(obj["label"])
                    if adr is None:
                        continue
                    pos = obj["pos_world"]
                    quat = obj.get("quat_world", [1.0, 0.0, 0.0, 0.0])
                    data.qpos[adr : adr + 3] = pos
                    data.qpos[adr + 3 : adr + 7] = quat

                mujoco.mj_forward(model, data)
                viewer.sync()

                elapsed = time.monotonic() - t0
                if elapsed < frame_dt:
                    time.sleep(frame_dt - elapsed)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
