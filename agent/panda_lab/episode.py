"""Run one feedback session and capture synchronized full body and detail views."""

from contextlib import ExitStack
import json
from time import perf_counter_ns
import subprocess
import cv2
import numpy as np
import mujoco as mj
from .workcell import ROOT
from .wrist import WristViews
from .bridge import Preview, chains, sample, project
from .material import Monitor
from agent.open_lab.episode import F, Z


class Film:
    def __init__(self, stack, m, folder):
        self.view = stack.enter_context(mj.Renderer(m, height=480, width=800))
        self.enc = stack.enter_context(
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    "800x880",
                    "-r",
                    "20",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(folder / "run.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        )
        stack.callback(self.enc.stdin.close)
        self.wide = mj.MjvCamera()
        self.wide.lookat[:] = [0, 0, 0.35]
        self.wide.distance = 1.57
        self.wide.azimuth = 87
        self.wide.elevation = -23
        self.detail = mj.MjvCamera()
        self.detail.distance = 0.61
        self.detail.azimuth = 96
        self.detail.elevation = -46
        self.detail.lookat[:] = [0, 0, 0.075]

    def write(self, d, label, t, title, wrists=None):
        self.view.update_scene(d, camera=self.wide)
        wide = cv2.cvtColor(self.view.render(), cv2.COLOR_RGB2BGR)
        if wrists is None:
            self.view.update_scene(d, camera=self.detail)
            wrists = cv2.cvtColor(self.view.render(), cv2.COLOR_RGB2BGR)[80:400]
        wide = np.vstack((wide, wrists))
        img = cv2.copyMakeBorder(
            wide, 40, 40, 0, 0, cv2.BORDER_CONSTANT, value=(32, 24, 16)
        )
        for y, s in [(27, title), (867, f"{t:.2f} s    {label.upper()}")]:
            cv2.putText(
                img,
                s,
                (16, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (185, 245, 218),
                1,
                cv2.LINE_AA,
            )
        self.enc.stdin.write(img.tobytes())


def height(depth, pt):
    z = depth
    y, x = np.nonzero((z < Z - 0.004) & (z > Z - 0.06))
    dist = np.hypot(
        (x - 319.5) * z[y, x] / F - pt[0], (239.5 - y) * z[y, x] / F - pt[1]
    )
    valid = dist < 0.016
    if not np.any(valid):
        return None
    return [pt[0], pt[1], float(np.median(Z - z[y[valid], x[valid]]))]


def release_surface(depth, point):
    """Upper envelope under the sole, including bunched fabric near its edges."""
    y, x = np.nonzero((depth < Z - 0.004) & (depth > Z - 0.26))
    z = depth[y, x]
    nearby = (np.abs((x - 319.5) * z / F - point[0]) < 0.033) & (
        np.abs((239.5 - y) * z / F - point[1]) < 0.033
    )
    return [*point[:2], float(np.max(Z - z[nearby], initial=0))]


def fabric_patch(depth, point, interior=True):
    # Prefer a broad, flat contact patch over a silhouette boundary.
    visible = ((depth < Z - 0.004) & (depth > Z - 0.058)).astype(np.float32)
    distance = cv2.distanceTransform(visible.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.nonzero(visible)
    z = depth[y, x]
    xx = (x - 319.5) * z / F
    yy = (239.5 - y) * z / F
    dr = np.hypot(xx - point[0], yy - point[1])
    if not len(dr) or min(dr) > 0.042:
        return None
    idx = np.argmin(
        dr + 0.002 * np.maximum(0, (10 if interior else 3) - distance[y, x])
    )
    return height(depth, [xx[idx], yy[idx]])


def peaks(depth, floor):
    # A calibrated height slice, set by the user-selected grasp surfaces.
    h = Z - depth
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        ((h > floor) & (h < 0.19)).astype(np.uint8)
    )
    points = []
    for k in range(1, count):
        x, y, w, b, n = stats[k]
        if n < 45 or w > 72 or b > 72 or min(w, b) < 0.58 * max(w, b):
            continue
        crop = h[y : y + b, x : x + w]
        mask = labels[y : y + b, x : x + w] == k
        peak = float(crop[mask].max())
        yy, xx = np.nonzero(mask & (crop >= peak - 0.005))
        points.append(
            [
                (float(xx.mean()) + x - 319.5) * (Z - peak) / F,
                (239.5 - float(yy.mean()) - y) * (Z - peak) / F,
                peak,
            ]
        )
    return points


def surface_cloud(depth):
    y, x = np.nonzero((depth < Z - 0.003) & (depth > Z - 0.17))
    z = depth[y, x]
    xy = np.rint(
        np.stack(((x - 319.5) * z / F, (239.5 - y) * z / F), axis=1) / 0.003
    ).astype(np.int32)
    cells, idx = np.unique(xy, axis=0, return_inverse=True)
    top = np.zeros(len(cells))
    np.maximum.at(top, idx.ravel(), Z - z)
    return np.round(np.column_stack((cells * 0.003, top)), 5).tolist()


def execute(m, d, args, depth, scan, folder):
    start = perf_counter_ns()
    vac = m.nu == 20
    pinch_cloth = not vac and m.nflex > 0
    checks = []
    metrics = []
    rust_wait = []
    images = []
    preview = Preview(args["scene"], depth)
    monitor = Monitor(m)
    init = dict(
        age_ticks=round(args.get("delay_ms", 0) / 10),
        pinch_cloth=pinch_cloth,
        chains=chains(preview.model),
        initial=sample(d),
        steps=project(depth, args["moves"]),
    )
    moving = any(step["op"] == "lift" for step in init["steps"])
    if moving:
        floor = (
            min(
                p[2]
                for p in next(step for step in init["steps"] if step["op"] == "lift")[
                    "at"
                ]
            )
            * 0.74
        )
        init["initial"]["sight"] = {"t": 1e-6, "peaks": peaks(depth, floor)}
    for path, obj in [("request", args), ("program", init)]:
        (folder / f"{path}.json").write_text(json.dumps(obj, indent=2))
    title = f"FULCRUM   /   TWO PANDAS    +    {args['scene'].upper()}     /     MUJOCO     {args['seed']}"
    log = []
    warning = None
    rejected = []
    scans = 0
    with ExitStack() as stack:
        film = Film(stack, m, folder)
        views = None
        panels = None
        if args.get("wrist_rgb"):
            views = WristViews(
                stack.enter_context(mj.Renderer(m, height=320, width=400))
            )
        ctl = stack.enter_context(
            subprocess.Popen(
                [ROOT / "target/release/panda_motion"],
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        )
        stack.callback(ctl.stdin.close)

        def send(data):
            print(json.dumps(data, allow_nan=False), file=ctl.stdin, flush=True)

        send(init)
        film.write(d, "camera plan", 0, title)
        for _ in range(4500 * len(args["moves"]) + 1000 + init["age_ticks"]):
            wait = perf_counter_ns()
            line = ctl.stdout.readline()
            rust_wait.append((perf_counter_ns() - wait) / 1e6)
            if not line:
                raise ValueError("motion controller rejected program")
            msg = json.loads(line)
            if "status" in msg:
                break
            if "metrics" in msg:
                metrics.append(msg["metrics"])
                send(True)
                continue
            if "cloud" in msg:
                image, fresh = scan()
                preview.refresh(fresh)
                cv2.imwrite(str(folder / f"inspection-{len(images)}.png"), image)
                images.append(len(log))
                send(surface_cloud(fresh))
                continue
            if "check" in msg:
                checks.append({k: msg[k] for k in ("phase", "plan_us") if k in msg})
                warning = preview.check(msg)
                if warning:
                    rejected.append(warning)
                send(not warning)
                continue
            if "surface" in msg or "smooth" in msg:
                pts = msg.get("surface", msg.get("smooth"))
                image, fresh = scan()
                cv2.imwrite(str(folder / f"view-{scans}.png"), image)
                scans += 1
                preview.refresh(fresh)
                if "smooth" in msg:
                    # Select two interior patches from the observed folded silhouette.
                    y, x = np.nonzero((fresh < Z - 0.006) & (fresh > Z - 0.075))
                    if not len(x):
                        send([])
                        continue
                    z = fresh[y, x]
                    px = (x - 319.5) * z / F
                    py = (239.5 - y) * z / F
                    pts = [
                        [float(np.quantile(px, v)), float(np.median(py)), 0.0]
                        for v in (0.30, 0.70)
                    ]
                    marks = [height(fresh, p) for p in pts]
                else:
                    marks = [
                        fabric_patch(fresh, p, msg.get("interior", True)) for p in pts
                    ] + [release_surface(fresh, p) for p in msg["landing"]]
                send(marks if all(marks) else [])
                continue
            previous = d.ctrl.copy()
            for i in range(2):
                j = i * (9 + vac)
                d.ctrl[j : j + 7] = msg["q"][i]
                d.ctrl[j + 7 : j + 9] = msg["gap"][i]
                if vac:
                    d.ctrl[j + 9] = msg["vac"][i]
            bump = False
            skin = np.zeros(16)
            delta = (d.ctrl - previous) * 0.1
            if vac:  # on/off valves
                for valve in (9, 19):
                    previous[valve] = d.ctrl[valve]
                    delta[valve] = 0.0
            for sub in range(1, 11):
                d.ctrl[:] = previous + sub * delta
                mj.mj_step(m, d)
                monitor.step(d)
                skin = np.maximum(skin, d.sensordata[-16:])
                bump = bump or skin.max() > 0.05
            fault = "link contact" if bump else None
            if any(w.number for w in d.warning):
                fault = "physics warning"
            obs = sample(d, fault)
            if bump:
                for k in np.flatnonzero(skin > 0.05):
                    monitor.hits.add(
                        m.site(m.sensor_objid[m.nsensor - 16 + k]).name + " pressure"
                    )
            if (
                moving
                and len(log) % 20 == 19
                and msg["phase"] not in ("lift", "proof hold")
            ):
                _, live = scan()
                obs["sight"] = dict(t=(len(log) + 1) / 100, peaks=peaks(live, floor))
            if pinch_cloth:
                obs["aperture"] = (
                    d.sensordata[:-22].reshape(2, -1)[:, 7:9].sum(axis=1).tolist()
                )
            log.append(dict(**obs, phase=msg["phase"], skin=skin.tolist()))
            if (vac or pinch_cloth) and msg["phase"] == "fold" and len(log) % 25 == 0:
                image, live = scan()
                cv2.imwrite(str(folder / f"tracking-{len(log)}.png"), image)
                region = (live < Z - 0.004) & (live > Z - 0.18)
                log[-1]["visible_depth_pixels"] = int(region.sum())
                obs["cloth"] = surface_cloud(live)[::12]
                log[-1]["cloth_samples"] = len(obs["cloth"])

            if len(log) % 5 == 0:
                if views:
                    started = perf_counter_ns()
                    panels, flow = views.observe(d)
                    obs["wrist_rgb"] = [flow["left"], flow["right"]]
                    log[-1]["wrist_rgb"] = dict(
                        tick=len(log),
                        motion=flow,
                        processing_ns=perf_counter_ns() - started,
                    )
                film.write(d, msg["phase"], len(log) * 0.01, title, panels)
            send(obs)
        else:
            ctl.terminate()
            msg = dict(status="episode expired", stages=None)
        (folder / "metrics.json").write_text(
            json.dumps(
                dict(checks=checks, events=metrics, inspections=images), indent=2
            )
        )
        result = dict(
            elapsed_ms=round((perf_counter_ns() - start) / 1e6, 3),
            rust_reply_p95_ms=round(float(np.percentile(rust_wait, 95)), 4),
            trajectory_ms=round(sum(row.get("plan_us", 0) for row in checks) / 1000, 3),
            **msg,
            scene=args["scene"],
            seed=args["seed"],
            seconds=round(len(log) / 100, 2),
            directory=folder.name,
            blocked=warning,
            rejected=rejected,
            hits=sorted(monitor.hits),
            broken=len(monitor.broken),
            peak_shell_N=round(monitor.peak, 3),
            last=log[-1]["phase"] if log else "planning",
        )
        for _ in range(12):
            film.write(d, warning or msg["status"], len(log) * 0.01, title, panels)
        film.enc.stdin.close()
        if film.enc.wait():
            raise RuntimeError("encoding error")
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        (folder / "trace.json").write_text(json.dumps(log))
        return result
