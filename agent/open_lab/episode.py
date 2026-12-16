"""Camera calibration, feedback transport, recording and test fault injection."""

import json
import subprocess
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import mujoco as mj
import cv2

F = 240 / np.tan(np.deg2rad(21))
Z = 0.85


def ray(depth, uv):
    x, y = uv
    if not (2 <= x < 638 and 2 <= y < 478):
        raise ValueError("invalid ray")
    z = float(np.median(depth[y - 1 : y + 2, x - 1 : x + 2]))
    if not 0.49 < z < 0.86:
        raise ValueError("depth invalid")
    return [float((x - 319.5) * z / F), float((239.5 - y) * z / F), max(0.0001, Z - z)]


def project(depth, actions):
    plan = []
    if not 1 <= len(actions) <= 6:
        raise ValueError("invalid program")
    for cmd in actions:
        move = dict(cmd)
        for k in ("at", "to"):
            if k in cmd:
                move[k] = (
                    [ray(depth, p) if p else None for p in cmd[k]]
                    if cmd["op"] == "fold"
                    else ray(depth, cmd[k])
                )
        if cmd["op"] != "fold":
            move["span"] = move.pop("span_px") * (Z - move["at"][2]) / F
        plan.append(move)
    return plan


def rescan(sensor, d, p):
    sensor.update_scene(d, camera="overhead")
    sensor.enable_depth_rendering()
    depth = sensor.render()
    sensor.disable_depth_rendering()
    y, x = np.nonzero((depth < Z - 0.004) & (depth > Z - 0.06))
    z = depth[y, x]
    delta = np.hypot((x - 319.5) * z / F - p[0], (239.5 - y) * z / F - p[1])
    if not len(x) or delta.min() > 0.04:
        return []
    i = np.argmin(delta)
    return ray(depth, [int(x[i]), int(y[i])])


def track_edge(depth, pair):
    # Re-find the two local corners in the observed silhouette. Keep the
    # original aim if a small patch around it is still supported.
    y, x = np.nonzero((depth < Z - 0.004) & (depth > Z - 0.055))
    z = depth[y, x]
    points = np.column_stack(((x - 319.5) * z / F, (239.5 - y) * z / F, Z - z))
    if not len(points):
        return []
    axis = np.subtract(pair[1][:2], pair[0][:2])
    axis /= max(np.linalg.norm(axis), 1e-6)
    normal = np.array([axis[1], -axis[0]])
    result = []
    for i, p in enumerate(pair):
        delta = points[:, :2] - p[:2]
        dist = np.linalg.norm(delta, axis=1)
        if dist.min() > 0.042:
            return []
        mask = dist < 0.048
        local = delta[mask]
        tangent = axis * (2 * i - 1)
        offsets = np.array(
            [np.percentile(local @ vec, 98) for vec in (tangent, normal)]
        )
        desired = np.clip(offsets - 0.013, -0.035, 0.035)
        desired[np.abs(desired) < 0.007] = 0
        target = desired[0] * tangent + desired[1] * normal
        best = np.argmin(np.linalg.norm(delta - target, axis=1))
        result.extend(points[best].tolist())
    return result


def run(m, d, depth, args, folder, camera):
    plan = project(depth, args["moves"])
    (folder / "request.json").write_text(json.dumps(args, indent=2))
    (folder / "rays.json").write_text(json.dumps(plan))
    binary = Path(__file__).resolve().parents[2] / "target/release/visual_servo"
    angle = mj.MjvCamera()
    angle.azimuth = 98
    angle.elevation = -49 if m.nu == 8 else -29
    angle.distance = 0.78 if m.nu == 8 else 0.68
    angle.lookat[:] = [0, 0, 0.057 if m.nu == 8 else 0.118]
    log = []
    dropped = False
    lose = 0
    with ExitStack() as stack:
        enc = stack.enter_context(
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    "640x560",
                    "-r",
                    "20",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(folder / "run.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        )
        stack.callback(enc.stdin.close)
        rust = stack.enter_context(
            subprocess.Popen(
                [binary], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        )
        stack.callback(rust.stdin.close)

        def send(data):
            print(json.dumps(data, allow_nan=False), file=rust.stdin, flush=True)

        def frame(label):
            camera.update_scene(d, camera=angle)
            img = cv2.cvtColor(camera.render(), cv2.COLOR_RGB2BGR)
            img = cv2.copyMakeBorder(
                img, 40, 40, 0, 0, cv2.BORDER_CONSTANT, value=(35, 25, 17)
            )
            for y, s in [
                (
                    26,
                    "FULCRUM    /    "
                    + args["scene"].upper()
                    + "    /    SIM     "
                    + str(args["seed"]),
                ),
                (546, f"{len(log) / 100:.2f} s      {label.upper()}"),
            ]:
                cv2.putText(
                    img,
                    s,
                    (18, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (180, 245, 215),
                    1,
                    cv2.LINE_AA,
                )
            enc.stdin.write(img.tobytes())

        send(plan)
        send(d.sensordata.tolist())
        for i in range(6000):
            line = rust.stdout.readline()
            if not line:
                raise RuntimeError("controller rejected request")
            reply = json.loads(line)
            if "status" in reply:
                break
            if "edge" in reply:
                camera.update_scene(d, camera="overhead")
                cv2.imwrite(
                    str(folder / "pre-hem.png"),
                    cv2.cvtColor(camera.render(), cv2.COLOR_RGB2BGR),
                )
                camera.enable_depth_rendering()
                fresh = camera.render()
                camera.disable_depth_rendering()
                send(track_edge(fresh, reply["edge"]))
                continue
            if "rescan" in reply:
                send(rescan(camera, d, reply["rescan"]))
                continue
            u = reply["u"]
            label = reply["phase"]
            if (
                args["drop"]
                and m.nu == 8
                and not dropped
                and label == "fold"
                and max(u[2] if u[3] else 0, u[6] if u[7] else 0) > 0.029
            ):
                dropped = True
                lose = 18
            if lose:
                u[3 if u[3] else 7] = 0.0
                label = "vacuum interrupted"
                lose -= 1
            d.ctrl[:] = u
            mj.mj_step(m, d, nstep=10)
            if any(w.number for w in d.warning):
                raise RuntimeError("solver warning")
            reading = d.sensordata.tolist()
            log.append(dict(phase=label, u=u, s=reading))
            if len(log) % 5 == 1:
                frame(label)
            send(reading)
        else:
            raise RuntimeError("bounded episode expired")
        for _ in range(16):
            frame(reply["status"])
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("encoder failed")
    result = {
        **reply,
        "dir": folder.name,
        "scene": args["scene"],
        "seed": args["seed"],
        "seconds": len(log) / 100,
        "interrupted": dropped,
    }
    (folder / "trace.json").write_text(json.dumps(log))
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    return result
