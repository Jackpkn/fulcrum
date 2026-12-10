"""Standalone zero-copy SHM video recorder for live 1 kHz Fulcrum MuJoCo runs.

Attaches read-only to `/tmp/fulcrum_bus.shm` + `/tmp/fulcrum_scene.xml` and records a
smooth H.264 MP4 video while the robot executes live (in parallel with the 3D viewer).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys
import time

import mujoco

from agent.scene_sync import SceneSyncHandles
from agent.shm_client import FulcrumShmClient
from agent.video_recorder import StreamingMp4Recorder


def main() -> int:
    parser = argparse.ArgumentParser(description="Record live Fulcrum SHM simulation to MP4")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    parser.add_argument("--xml-path", default="/tmp/fulcrum_scene.xml")
    parser.add_argument("--output", default="/Users/pawankumar/Projects/fulcrum/videos/fulcrum_panda_demo.mp4")
    parser.add_argument("--camera", default="overhead_cam")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--title", default="Fulcrum 1 kHz RGB-D Panda (Zero-Hardcode Live Demo)")
    parser.add_argument("--duration-s", type=float, default=0.0, help="0 = record until SIGINT/SIGTERM")
    parser.add_argument("--stop-file", default="", help="Stop cleanly when this file appears")
    args = parser.parse_args()
    stop_path = Path(args.stop_file) if args.stop_file else None
    if stop_path and stop_path.exists():
        stop_path.unlink()

    stop = False

    def _on_stop(_sig: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGTERM, _on_stop)

    client = FulcrumShmClient(args.shm_path)
    model = mujoco.MjModel.from_xml_path(args.xml_path)
    data = mujoco.MjData(model)
    handles = SceneSyncHandles.from_model(model)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
    if cam_id < 0:
        cam_id = -1

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    recorder = StreamingMp4Recorder(args.output, fps=args.fps)
    dt = 1.0 / max(1, args.fps)
    t0 = time.monotonic()

    try:
        while not stop:
            loop_start = time.monotonic()
            if stop_path is not None and stop_path.exists():
                break
            if args.duration_s > 0 and (loop_start - t0) >= args.duration_s:
                break
            world = client.observe_world()
            handles.apply(model, data, world)
            if cam_id >= 0:
                renderer.update_scene(data, camera=cam_id)
            else:
                renderer.update_scene(data)
            rgb = renderer.render()
            tel = world["telemetry"]
            ee = tel["ee_pos"]
            fz = tel["ext_force_world"][2]
            n_obj = len(world.get("objects", []))
            n_cl = len(world.get("clusters", []))
            sub = (
                f"t={loop_start - t0:5.1f}s | ee=[{ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}] "
                f"| Fz={fz:+.1f}N | tags={n_obj} clusters={n_cl}"
            )
            recorder.write_frame(rgb, title=args.title, subtitle=sub, badge="1 kHz RGB-D", badge_ok=True)
            elapsed = time.monotonic() - loop_start
            if elapsed < dt:
                time.sleep(dt - elapsed)
    finally:
        renderer.close()
        info = recorder.close()
        client.close()
        print(f"Recorded MP4: {info}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
