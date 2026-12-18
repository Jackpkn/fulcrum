"""Offline scoring and video only. These transforms never enter the controller."""

import json
import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np
import mujoco as mj
from agent.panda_lab.oak import build_oak


def review(folder, m, d, r):
    log = json.loads((folder / "log.json").read_text())
    frames = np.load(folder / "frames.npy")
    heights = []
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [-0.08, 0.135, 0.245]
    cam.azimuth = 58
    cam.elevation = -18
    cam.distance = 1.27
    m.vis.global_.fovy = 36
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "800x480",
            "-r",
            "10",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(folder / "video.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as film:
        for k, q in enumerate(frames):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            b = d.body("pepsi_bottle")
            jar = d.body("clear_glass_jar")
            heights.append(b.xpos[2])
            if k % 2 and k != len(frames) - 1:
                continue
            r.update_scene(d, camera=cam)
            img = r.render().copy()
            cv2.rectangle(img, (0, 0), (800, 40), (15, 32, 45), -1)
            cv2.putText(
                img,
                folder.name
                + "    /    "
                + log["samples"][5 * k][0]
                + "    /    %.2f s" % (k / 20),
                (18, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (196, 251, 230),
                1,
                cv2.LINE_AA,
            )
            film.stdin.write(img.tobytes())
        film.stdin.close()
        if film.wait():
            raise RuntimeError("encoding failed")
    cv2.imwrite(str(folder / "end.jpg"), img[:, :, ::-1])
    pairs = {tuple(sorted(m.geom(g).name for g in c.geom)) for c in d.contact}
    audit = dict(
        max_lift_mm=round(1000 * (max(heights) - heights[0]), 1),
        base_above_jar_origin_mm=round(1000 * (b.xpos[2] - jar.xpos[2]), 1),
        bottle_tilt_deg=round(
            float(np.degrees(np.arccos(np.clip(b.xmat[8], -1, 1)))), 1
        ),
        contacts=[p for p in sorted(pairs) if any("pepsi" in n for n in p)],
    )
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))
    print(folder, audit, flush=True)


if __name__ == "__main__":
    m, d = build_oak()
    with mj.Renderer(m, height=480, width=800) as r:
        for f in sys.argv[1:]:
            review(Path(f), m, d, r)
