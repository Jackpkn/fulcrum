"""Sensor-driven cap ratchet on the optional threaded oak fixture."""

import argparse
import json
from agent.panda_lab.cap_sensing import detect_cap, probe_fn, validate_recentered_cap
from agent.open_lab.episode import F
from pathlib import Path
import numpy as np
from agent.panda_lab.oak import build_oak, mj
from agent.panda_lab.oak_thread import runout
from agent.panda_lab.bridge import sample
from .oak_insert import Trial, HEIGHT, scan


class Opening(Trial):
    def advance(self):
        super().advance()
        runout(self.m, self.d)

    def twist(self, angle, phase, gap):
        q = np.array(sample(self.d)["q"])
        delta = angle - q[0, -1]
        n = int(100 * abs(delta) / 1.80) + 12
        path = np.repeat(q[None], n, axis=0)
        path[:, 0, -1] += delta * np.linspace(0, 1, n)
        depth = 0.0
        if gap[0] <= 0:
            low = self.targets.copy()
            low[0, 2] -= 0.010
            basis = (
                np.asarray(self.plan(q.tolist(), low, 0.12, gap, phase)[-1])[0, :6]
                - q[0, :6]
            )
        error = self.preview.check(dict(check=path, gap=[max(gap[0], 0.017), gap[1]]))
        if error:
            raise RuntimeError(error)
        for i, v in enumerate(path):
            if gap[0] <= 0:
                axial = sample(self.d)["axial"][0]
                depth = np.clip(
                    depth + np.clip((axial + 1.0) * 0.0015, -0.01, 0.01), -0.28, 0.35
                )
                v[0, :6] += basis * depth
            self.step(phase, v, gap)
            if gap[0] <= 0 and min(sample(self.d)["contact"][0]) < 0.05:
                raise RuntimeError("Pinch lost")
        for _ in range(10):
            self.step(phase, path[-1], gap)
        print(
            phase,
            np.round(self.d.sensordata[7:11], 3),
            round(sample(self.d)["axial"][0], 2),
            flush=True,
        )

    def probe(self, neutral, closed):
        start = self.d.site("left_ee_tip").xpos.copy()
        goal = self.targets.copy()
        goal[0] = start
        goal[0, 2] += 0.017
        path = self.plan(sample(self.d)["q"], goal, 0.075, closed, "Probe")
        stable = 0
        for q in path + [path[-1]] * 12:
            self.step("Probe", q, closed)
            obs = sample(self.d)
            load = obs["axial"][0] - neutral
            rise = float(self.d.site("left_ee_tip").xpos[2] - start[2])
            evidence = probe_fn()(
                *obs["contact"][0], float(sum(self.d.sensordata[7:9])), load, rise
            )
            if evidence < 0:
                raise RuntimeError("Invalid or lost pinch on probe")
            stable = stable + 1 if evidence == 2 else 0
            if evidence == 1 or stable >= 6:
                self.probes.append(
                    dict(
                        rise_mm=round(1000 * rise, 2),
                        load_N=round(load, 2),
                        clear=stable >= 6,
                    )
                )
                print(self.probes[-1], flush=True)
                return stable >= 6
        raise RuntimeError("Inconclusive load probe")

    def retract_and_rescan(self, observe_targets, attempt_idx, safe_z):
        opened = [0.036, 0.036]
        target = self.targets.copy()
        target[0, 2] = max(float(target[0, 2]) + 0.065, safe_z)
        self.move("Retract lift", target, opened, 0.28, settle=6)
        self.move("Retract home", observe_targets, opened, 0.32, settle=10)
        depth = scan(self.m, self.d, self.out, name=f"depth_retry_{attempt_idx}.npy")
        return detect_cap(depth, HEIGHT, F)

    def open_cap(self, top, observe_targets=None, max_retries=2):
        opened = [0.029, 0.036]
        closed = [0.0, 0.036]
        cur_top = np.array(top, dtype=float)
        attempt = 0
        self.first_attempt_status = None
        while len(self.history) < 6500:
            try:
                target = self.targets.copy()
                target[0] = cur_top + [0, 0, 0.05]
                self.move("Approach", target, opened, 0.32)
                self.twist(2.35, "Align", opened)
                neutral = sample(self.d)["axial"][0]
                target[0, 2] = cur_top[2] - 0.009
                self.move("Descend", target, opened, 0.12)
                # Elapsed feedback ticks only bound failure. No turn count implies release.
                while len(self.history) < 6500:
                    self.move("Pinch", target, closed, settle=10)
                    if min(sample(self.d)["contact"][0]) < 0.1:
                        raise RuntimeError("Empty pinch")
                    press = target.copy()
                    press[0, 2] -= 0.002
                    self.move("Preload", press, closed, 0.04, settle=4)
                    self.twist(-2.18, f"Twist {len(self.probes) + 1}", closed)
                    if self.probe(neutral, closed):
                        break
                    self.move("Regrip", press, opened, settle=6)
                    target[0, 2] += 0.0025
                    self.move("Follow", target, opened, settle=4)
                    self.twist(2.35, "Reset", opened)
                else:
                    raise RuntimeError("Search time exhausted")
                if self.first_attempt_status is None:
                    self.first_attempt_status = "held clear"
                target[0, 2] += 0.065
                self.move("Lift", target, closed, 0.12, guard=True, reference=neutral)
                if self.targets[0, 2] < target[0, 2] - 0.005:
                    raise RuntimeError("Lift resisted")
                target[0, 0] -= 0.12
                self.move("Transfer", target, closed, 0.19, settle=60)
                return
            except RuntimeError as err:
                msg = str(err)
                if self.first_attempt_status is None:
                    self.first_attempt_status = msg
                recoverable = msg in (
                    "Pinch lost",
                    "Empty pinch",
                    "Invalid or lost pinch on probe",
                )
                if (
                    not recoverable
                    or observe_targets is None
                    or attempt >= max_retries
                ):
                    raise
                attempt += 1
                new_top = self.retract_and_rescan(
                    observe_targets, attempt, float(cur_top[2]) + 0.075
                )
                delta = validate_recentered_cap(cur_top, new_top)
                self.retries.append(
                    dict(
                        attempt=attempt,
                        reason=msg,
                        prev_top=np.round(cur_top, 5).tolist(),
                        new_top=np.round(new_top, 5).tolist(),
                        delta_xy_mm=round(float(np.hypot(delta[0], delta[1]) * 1000.0), 2),
                        delta_z_mm=round(float(delta[2] * 1000.0), 2),
                    )
                )
                print("RECENTER", self.retries[-1], flush=True)
                cur_top = new_top
        raise RuntimeError("Search time exhausted")


def execute(out, bottle=None, saved=None):
    out.mkdir(parents=True)
    m, d = build_oak(threaded=True, bottle=bottle)
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 100
    m.cam("overhead").pos[:] = [0, 0, HEIGHT]
    mj.mj_step(m, d, nstep=250)
    depth = np.load(saved) if saved else scan(m, d, out)
    ctl = Opening(m, d, out)
    ctl.probes = []
    ctl.retries = []
    ctl.first_attempt_status = None
    observe_targets = ctl.targets.copy()
    ctl.step("Observe", sample(d)["q"], [0.036, 0.036])
    try:
        ctl.open_cap(detect_cap(depth, HEIGHT, F), observe_targets=observe_targets)
    except RuntimeError as e:
        ctl.save(str(e))
    else:
        ctl.save("held clear")
    (out / "probes.json").write_text(json.dumps(ctl.probes))
    (out / "retries.json").write_text(
        json.dumps(
            dict(
                first_attempt_status=ctl.first_attempt_status,
                retries=ctl.retries,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--depth", type=Path)
    a = p.parse_args()
    execute(a.out, saved=a.depth)
