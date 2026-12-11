"""Live 60 FPS interactive 3D MuJoCo viewer mirroring Fulcrum's POSIX shared-memory blackboard.

Run on macOS via `mjpython`:
    /Users/pawankumar/Projects/teleop-lab/.venv/bin/mjpython -m evals.live_viewer \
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

from evals.common.scene_sync import SceneSyncHandles
from evals.common.shm_client import FulcrumShmClient


def _wait_for_files(shm_path: Path, xml_path: Path, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if shm_path.is_file() and xml_path.is_file():
            return
        time.sleep(0.05)
    raise FileNotFoundError(
        f"Timed out waiting for {shm_path} and {xml_path}. Start fulcrum_daemon first."
    )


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
    handles = SceneSyncHandles.from_model(model)
    shm_inode = os.stat(shm_path).st_ino
    client = FulcrumShmClient(shm_path)

    frame_dt = 1.0 / max(10.0, args.fps)
    print(
        f"[fulcrum-viewer] live 3D window attached | shm={shm_path} | "
        f"free={[o.label for o in handles.free_objs]} | slides={[s.label for s in handles.slide_objs]}"
    )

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
                handles.apply(model, data, world)
                viewer.sync()

                elapsed = time.monotonic() - t0
                if elapsed < frame_dt:
                    time.sleep(frame_dt - elapsed)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
