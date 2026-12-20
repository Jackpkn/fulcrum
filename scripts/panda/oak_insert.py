"""Sensor-guided vertical pinch and insertion experiment on the oak scene."""

import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from agent.open_lab.episode import F
from agent.panda_lab.oak import build_oak
from agent.panda_lab.bridge import chains, sample, Preview
from agent.panda_lab.workcell import ROOT, SIDES

HEIGHT = 1.25


def surface(depth, uv, r):
    x, y = uv
    region = depth[y - r : y + r, x - r : x + r]
    z = float(region.min())
    v, u = np.where(region < z + 0.002)
    if len(u) < 20 or not 0 < z < HEIGHT:
        raise ValueError("Insufficient surface")
    return np.array(
        [
            (u.mean() + x - r - 319.5) * z / F,
            (239.5 - v.mean() - y + r) * z / F,
            HEIGHT - z,
        ]
    )


def scan(m, d, out, name="depth.npy"):
    with mj.Renderer(m, height=480, width=640) as r:
        r.update_scene(d, camera="overhead")
        r.enable_depth_rendering()
        depth = r.render().copy()
    np.save(out / name, depth)
    return depth


class Trial:
    def __init__(self, m, d, out, active=0):
        self.active = active
        self.m, self.d, self.out = m, d, out
        self.calibration = chains(m)
        # Use the calibrated empty workcell for inter-arm and bench checks only.
        self.preview = Preview("oak", np.full((480, 640), 0.85))
        self.history = []
        self.frames = []
        self.targets = np.array([d.site(s + "_ee_tip").xpos for s in SIDES])
        self.events = set()

    def advance(self):
        mj.mj_step(self.m, self.d)

    def step(self, phase, q, gap):
        m, d = self.m, self.d
        prev = d.ctrl.copy()
        target = prev.copy().reshape(2, 9)
        target[:, :7] = q
        target[:, 7:] = np.array(gap)[:, None]
        for t in range(1, 6):
            d.ctrl[:] = prev + (target.ravel() - prev) * t / 5
            self.advance()
            # Offline contact audit only.
            for c in d.contact:
                names = [m.body(m.geom_bodyid[g]).name for g in c.geom]
                if any(s.startswith(("left_", "right_")) for s in names):
                    self.events.add(" / ".join(sorted(names)))
        if len(self.history) % 5 == 0:
            self.frames.append(d.qpos.copy())
        self.history.append(
            [
                phase,
                float(d.time),
                *sample(d)["contact"][self.active],
                *d.sensordata[:-22].reshape(2, -1)[self.active, 7:9].tolist(),
            ]
        )

    def plan(self, q, target, speed, gap, name, quats=None):
        req = dict(
            chains=self.calibration,
            q=q,
            goals=target.tolist(),
            arc=[0.0, 0.0],
            speed=speed,
        )
        if quats is not None:
            req["quats"] = np.asarray(quats, dtype=float).tolist()
        answer = json.loads(
            subprocess.check_output(
                [ROOT / "target/release/panda_reach"], input=json.dumps(req).encode()
            )
        )
        if "Err" in answer:
            raise RuntimeError(name + " " + answer["Err"])
        path = answer["Ok"]
        # A close command specifies actuator preload, not a measured jaw size.
        # Preview the wider of current and commanded spans without pad interpenetration.
        measured = self.d.sensordata[:-22].reshape(2, -1)[:, 7:9].mean(axis=1)
        preview_gap = np.maximum(np.maximum(measured, gap), 0.001).tolist()
        fault = self.preview.check(dict(check=path, gap=preview_gap))
        if fault:
            raise RuntimeError(name + " blocked: " + fault)
        return path

    def move(
        self,
        name,
        target,
        gap,
        speed=0.19,
        settle=18,
        guard=False,
        reference=None,
        quats=None,
    ):
        path = self.plan(sample(self.d)["q"], target, speed, gap, name, quats=quats)
        force = sample(self.d)["axial"][self.active] if reference is None else reference
        for k, q in enumerate(path + [path[-1]] * settle):
            self.step(name, q, gap)
            obs = sample(self.d)
            if (
                name in ("Lift", "Transfer", "Lower")
                and min(obs["contact"][self.active]) < 0.05
            ):
                raise RuntimeError("pad contact lost during " + name)
            if guard and k > 8 and abs(obs["axial"][self.active] - force) > 3:
                print("load stop", name, k, flush=True)
                break
            if (
                name in ("Lift", "Transfer", "Lower")
                and sum(self.d.sensordata[:-22].reshape(2, -1)[self.active, 7:9])
                < 0.009
            ):
                raise RuntimeError("lost pinch during " + name)
        print(
            name,
            np.round(self.d.site(SIDES[self.active] + "_ee_tip").xpos, 4),
            np.round(self.d.sensordata[:-22].reshape(2, -1)[self.active, 7:11], 3),
            round(obs["axial"][self.active], 2),
            flush=True,
        )
        self.targets = np.array([self.d.site(s + "_ee_tip").xpos for s in SIDES])

    def run(self, cap, rim):
        target = self.targets.copy()
        opened = [0.033, 0.036]
        closed = [0.0, 0.036]
        if self.brace is not None:
            target[1] = self.brace + [0, 0, 0.05]
            self.move("Brace approach", target, opened)
            target[1] = self.brace - [0, 0, 0.012]
            self.move("Brace rim", target, opened, 0.07)
            opened[1] = closed[1] = 0.001
            self.move("Hold rim", target, opened)
            if min(sample(self.d)["contact"][1]) < 0.1:
                raise RuntimeError("no two-pad brace")
        target[0] = cap + [0, 0, 0.055]
        self.move("Approach", target, opened)
        target[0, 2] = cap[2] - self.pinch
        self.move("Descend", target, opened, 0.07)
        # Check the prospective lift and transfer before closing on the bottle.
        if self.brace is not None:
            predicted = sample(self.d)["q"]
            high = target.copy()
            high[0, 2] += rim[2] + 0.045
            destination = high.copy()
            destination[0, :2] = rim[:2]
            for end in (high, destination):
                predicted = self.plan(predicted, end, 0.32, closed, "Paired preview")[
                    -1
                ]
        self.move("Pinch", target, closed, settle=25)
        if min(sample(self.d)["contact"][0]) < 0.1:
            raise RuntimeError("no two-pad pinch")
        target[0, 2] += rim[2] + 0.045
        self.move("Lift", target, closed, 0.34, settle=4)
        target[0, :2] = rim[:2]
        self.move("Transfer", target, closed, 0.32, settle=4)
        target[0, 2] = cap[2] - self.pinch + 0.01
        self.move("Lower", target, closed, 0.14, guard=True)
        self.move("Release", self.targets.copy(), opened)
        target[0, 2] = self.targets[0, 2] + 0.09
        self.move("Withdraw", target, opened, 0.14, settle=100)
        if self.brace is not None:
            opened[1] = 0.036
            self.move("Release rim", target, opened)
            target[1, 2] += 0.12
            self.move("Retract", target, opened, 0.14, settle=100)

    def save(self, status):
        np.save(self.out / "frames.npy", np.array(self.frames))
        (self.out / "log.json").write_text(
            json.dumps(
                dict(status=status, contacts=sorted(self.events), samples=self.history)
            )
        )
        print(status, sorted(self.events))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--depth", type=Path)
    cli.add_argument("--pinch", type=float, default=0.021)
    cli.add_argument("--brace", action="store_true")
    cli.add_argument("--cap", nargs=2, type=int, required=True)
    cli.add_argument("--rim", nargs=2, type=int, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    m, d = build_oak()
    m.cam("overhead").pos[:] = [0, 0, HEIGHT]
    mj.mj_step(m, d, nstep=250)
    depth = np.load(args.depth) if args.depth else scan(m, d, args.out)
    cap, rim = surface(depth, args.cap, 16), surface(depth, args.rim, 32)
    print(cap, rim)
    trial = Trial(m, d, args.out)
    trial.pinch = args.pinch
    trial.brace = None
    if args.brace:
        y, x = np.where(np.abs(depth - (HEIGHT - rim[2])) < 0.002)
        ids = np.flatnonzero((abs(x - args.rim[0]) < 30) & (abs(y - args.rim[1]) < 30))
        j = ids[np.argmax(y[ids])]
        trial.brace = np.array(
            [
                (x[j] - 319.5) * depth[y[j], x[j]] / F,
                (239.5 - y[j]) * depth[y[j], x[j]] / F,
                rim[2],
            ]
        )
    try:
        trial.run(cap, rim)
    except RuntimeError as e:
        for _ in range(80):
            trial.step(
                "Stop",
                d.ctrl.reshape(2, 9)[:, :7].copy(),
                d.ctrl.reshape(2, 9)[:, 7].copy(),
            )
        trial.save(str(e))
    else:
        trial.save("motion complete")


if __name__ == "__main__":
    main()
