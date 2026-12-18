"""Paired hover test. Plan from visible surfaces, audit contacts only after execution."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter
import cv2
import mujoco as mj
import numpy as np
from agent.panda_lab.oak import build_oak
from agent.panda_lab.bridge import Preview, chains, sample
from agent.panda_lab.workcell import ROOT, SIDES
from agent.open_lab.episode import ray, Z, F


def hover(depth, pixel):
    x, y = pixel
    p = ray(depth, pixel)
    # Clear the local rim even when the clicked pixel is inside a hollow vessel.
    radius = int(np.ceil(0.065 * F / (Z - p[2])))
    patch = depth[
        max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1
    ]
    p[2] = max(p[2], Z - float(patch.min())) + 0.075
    return p


def plan(preview, q, goals, arc):
    msg = dict(
        chains=chains(preview.model), q=q, goals=goals, arc=[arc] * 2, speed=0.32
    )
    res = json.loads(
        subprocess.check_output(
            [ROOT / "target/release/panda_reach"],
            input=json.dumps(msg, allow_nan=False).encode(),
        )
    )
    if "Err" in res:
        return None, res["Err"]
    path = res["Ok"]
    fault = preview.check(dict(check=path, gap=[0.036, 0.036]))
    return (None if fault else path), fault


def audit(m, d, events):
    for contact in d.contact:
        pair = [m.body(m.geom_bodyid[g]).name for g in contact.geom]
        if any(x.startswith(("left_", "right_")) for x in pair):
            events.add(" / ".join(sorted(pair)))


def run(out, jobs):
    out.mkdir(parents=True, exist_ok=False)
    m, d = build_oak()
    ticks = round(0.01 / m.opt.timestep)
    assert abs(ticks * m.opt.timestep - 0.01) < 1e-8
    mj.mj_step(m, d, nstep=round(0.5 / m.opt.timestep))
    home = [d.site(s + "_ee_tip").xpos.tolist() for s in SIDES]
    with mj.Renderer(m, height=480, width=640) as camera:
        camera.update_scene(d, camera="overhead")
        rgb = camera.render().copy()
        cv2.imwrite(str(out / "overhead.png"), rgb[:, :, ::-1])
        camera.enable_depth_rendering()
        depth = camera.render().copy()
    preview = Preview("oak", depth)
    results = []
    with (
        mj.Renderer(m, height=540, width=960) as view,
        subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "960x540",
                "-r",
                "20",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "reach.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as film,
    ):

        def frame(title):
            view.update_scene(d, camera="overview")
            img = view.render().copy()
            cv2.rectangle(img, (0, 0), (960, 40), (16, 29, 40), -1)
            cv2.putText(
                img,
                "FULCRUM   /   " + title,
                (18, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (197, 250, 234),
                1,
                cv2.LINE_AA,
            )
            film.stdin.write(img.tobytes())

        for job in jobs:
            targets = [hover(depth, uv) for uv in job["pixels"]]
            for name, goals in [(job["name"], targets), ("Return", home)]:
                record = dict(name=name, goals=goals, attempts=[])
                results.append(record)
                for arc in [0, 0.07]:
                    start = perf_counter()
                    path, fault = plan(preview, sample(d)["q"], goals, arc)
                    record["attempts"].append(
                        dict(
                            arc=arc,
                            error=fault,
                            ms=round((perf_counter() - start) * 1000, 1),
                        )
                    )
                    if path:
                        break
                if not path:
                    record["status"] = "rejected"
                    for _ in range(20):
                        frame(name + "   /   rejected before motion")
                    print(record, flush=True)
                    break
                events = set()
                start_time = d.time
                for k, q in enumerate(path + [path[-1]] * 40):
                    prev = d.ctrl.copy()
                    target = prev.copy()
                    target.reshape(2, 9)[:, :7] = q
                    for t in range(1, ticks + 1):
                        d.ctrl[:] = prev + (target - prev) * t / ticks
                        mj.mj_step(m, d)
                        audit(m, d, events)
                    if k % 5 == 0:
                        frame(
                            name + "   /   " + format(d.time - start_time, ".2f") + " s"
                        )
                error = [
                    round(
                        float(np.linalg.norm(d.site(s + "_ee_tip").xpos - p)) * 1000, 2
                    )
                    for s, p in zip(SIDES, goals)
                ]
                record.update(
                    status="pass" if max(error) < 10 and not events else "fail",
                    contacts=sorted(events),
                    error_mm=error,
                    seconds=round(d.time - start_time, 3),
                )
                print(record, flush=True)
                if record["status"] == "fail":
                    break
            (out / "results.json").write_text(json.dumps(results, indent=2))
            if results[-1]["status"] == "fail" or (
                results[-1]["status"] == "rejected" and not job.get("expect_block")
            ):
                break
        film.stdin.close()
        if film.wait():
            raise RuntimeError("Video encoder failed")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--jobs", type=Path, default=Path(__file__).parent / "fixtures/oak.json"
    )
    args = cli.parse_args()
    run(args.out, json.loads(args.jobs.read_text()))
