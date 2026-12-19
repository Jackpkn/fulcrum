"""Render the recorded trajectories with their original test articles."""

import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from agent.panda_lab.bottles import Bottle
from agent.panda_lab.oak import build_oak, mj


def render(folder, row):
    b = Bottle(**json.loads((folder / "fixture.json").read_text()))
    m, d = build_oak(threaded=True, bottle=b)
    m.geom("studio_sweep_floor").rgba[:] = [0.18, 0.24, 0.31, 1]
    m.light_diffuse[:] *= 0.54
    m.light_specular[:] *= 0.23
    m.vis.quality.offsamples = 0
    m.vis.global_.fovy = 36
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    frames = np.load(folder / "frames.npy")
    samples = json.loads((folder / "log.json").read_text())["samples"]
    n = len(frames)
    views = [
        ("Full motion 4x", ([0, 0, 0.365], 90, -29, 1.89), range(0, n, 8)),
        (
            "Final seconds 1x",
            ([b.x - 0.04, b.y, 0.215], 226, -14, 0.65),
            range(max(0, n - 110), n, 2),
        ),
    ]
    path = folder / "video.mp4"
    with (
        mj.Renderer(m, height=720, width=1280) as r,
        subprocess.Popen(
            "ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 10 -i - -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart".split()
            + [str(path)],
            stdin=subprocess.PIPE,
        ) as proc,
    ):
        for title, pose, indices in views:
            cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = pose
            for k in indices:
                d.qpos[:] = frames[k]
                mj.mj_forward(m, d)
                r.update_scene(d, camera=cam)
                im = r.render().copy()
                status = "OPENED" if row["opened"] else "FAILED"
                for y, label in [
                    (
                        0,
                        f"{folder.name}   {b.kind.upper()}    /    {b.resistance:.4f} Nm    /    {title}",
                    ),
                    (
                        664,
                        f"{k / 20:.1f}s   {samples[min(k * 5, len(samples) - 1)][0]}     |     Result: {status}   /   {row['controller']}",
                    ),
                ]:
                    cv2.rectangle(im, (0, y), (1280, y + 56), (16, 27, 42), -1)
                    cv2.putText(
                        im,
                        label,
                        (30, y + 38),
                        0,
                        0.88,
                        (245, 250, 255),
                        2,
                        cv2.LINE_AA,
                    )
                proc.stdin.write(im.tobytes())
        proc.stdin.write(im.tobytes() * 10)
    if proc.returncode:
        raise RuntimeError(path)
    print(path, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cards = []
    for i, row in enumerate(json.loads((root / "results.json").read_text()), 1):
        folder = root / f"{i:02}"
        render(folder, row)
        cards.append(
            f'<h2>{i:02} &middot; {row["kind"]} &middot; {row["resistance"]} Nm &middot; {"Opened" if row["opened"] else "Failed"}</h2><video controls preload="metadata" width="100%" src="{i:02}/video.mp4"></video>'
        )
    (root / "index.html").write_text(
        '<title>Fulcrum | Cap trials</title><body style="background:#101b2a;color:white;font:16px system-ui;max-width:1100px;margin:4% auto"><h1>Fulcrum / Simulated bottle trials</h1>4x full motion followed by real-time close-up. <a style="color:cyan" href="results.json">Sensor logs and scores</a>'
        + "".join(cards)
    )
