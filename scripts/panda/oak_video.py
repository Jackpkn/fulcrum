import sys
import json
import subprocess
import cv2
import numpy as np
from pathlib import Path
from agent.panda_lab.oak import build_oak, mj

out = Path("benchmarks/oak/wide")
out.mkdir(exist_ok=True)
threaded = "--threaded" in sys.argv
m, d = build_oak(threaded=threaded)
m.geom("studio_sweep_floor").rgba[:] = [0.18, 0.24, 0.31, 1]
m.light_diffuse[:] *= 0.54
m.light_specular[:] *= 0.23
m.vis.quality.offsamples = 2
m.vis.global_.fovy = 36
cam = mj.MjvCamera()
mj.mjv_defaultCamera(cam)
views = {
    "Wide": ([0, 0, 0.365], 90, -29, 1.89),
    "Side": ([-0.107, 0.25, 0.204], 226, -13, 0.595),
    "Above": ([0, -0.06, 0.12], 90, -76, 0.88),
}


def render(q, key):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = views[key]
    r.update_scene(d, camera=cam)
    return r.render().copy()


with mj.Renderer(m, height=720, width=1280) as r:

    def movie(name, title):
        frames = np.load(out.parent / name / "frames.npy")
        log = json.loads((out.parent / name / "log.json").read_text())["samples"]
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
                "1280x720",
                "-r",
                "20",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / (name + ".mp4")),
            ],
            stdin=subprocess.PIPE,
        ) as ff:

            def section(key, indices, reps):
                for k in indices:
                    im = render(frames[k], key)
                    label = f"{title}    /    {key}    /    {log[5 * k][0]}    /    {k / 20:.2f}s"
                    if threaded:
                        label += "   /   4x" if key == "Wide" else "   /   1x"
                    if reps == 2:
                        label += "    /    0.5x replay"
                    cv2.rectangle(im, (0, 0), (1280, 47), (16, 29, 40), -1)
                    cv2.putText(
                        im,
                        label,
                        (23, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.76,
                        (201, 247, 234),
                        2,
                        cv2.LINE_AA,
                    )
                    if k in (100, 115, len(frames) - 1):
                        cv2.imwrite(str(out / f"{name}-{key}-{k}.jpg"), im[:, :, ::-1])
                    for _ in range(reps):
                        ff.stdin.write(im.tobytes())

            if threaded:
                section("Wide", range(0, len(frames), 4), 1)
                phases = [sample[0] for sample in log[::5]]
                last = next((p for p in reversed(phases) if p.startswith("Twist")), None)
                start = phases.index(last) if last else 0
                section("Side", range(max(0, start - 10), len(frames)), 1)
            else:
                section("Wide", range(len(frames)), 1)
            grasp = next((i for i in range(len(frames)) if log[5 * i][0] == "Pinch"), 0)
            if not threaded:
                section("Above", range(max(0, grasp - 12), len(frames)), 2)
            ff.stdin.close()
            assert ff.wait() == 0
        print(name, flush=True)

    for run in sys.argv[1:]:
        if run != "--threaded":
            movie(
                run,
                ("Threaded simulation" if threaded else "Oak tabletop") + "  |  " + run,
            )
