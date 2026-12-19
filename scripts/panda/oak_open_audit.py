"""Offline opening score. Only the grader reads simulated joint positions."""

import sys
import json
from pathlib import Path
import numpy as np
from agent.panda_lab.oak import build_oak
from agent.platforms.ycb_bottle import THREAD_PITCH_M


def grade(folder, m):
    frames = np.load(folder / "frames.npy")

    def axis(name):
        return frames[:, m.joint("cap_" + name).qposadr[0]]

    turns = axis("spin") / (2 * np.pi)
    rise = axis("slide")
    radial = np.hypot(axis("x"), axis("y"))
    base = m.joint("pepsi_bottle_free").qposadr[0]
    quat = frames[:, base + 3 : base + 7]
    tilt = np.degrees(
        np.arccos(np.clip(1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1, 1))
    )
    # Require vertical clearance before transverse travel, and at least
    # half a second of separation. A cap falling through the bottle fails.
    spun = turns >= m.joint("cap_slide").range[1] / THREAD_PITCH_M
    clear = (rise > 0.025) & (radial > 0.05)
    lifted = np.flatnonzero((rise > 0.025) & spun)
    passed = bool(
        len(lifted)
        and tilt.max() < 10
        and radial[: lifted[0]].max(initial=0) < 0.01
        and len(clear) >= 10
        and clear[-10:].all()
        and rise.min() > -0.002
    )
    stats = dict(
        opened=passed,
        peak_turns=round(float(turns.max()), 3),
        vertical_mm=round(float(rise[-1] * 1000), 1),
        lateral_mm=round(float(radial[-1] * 1000), 1),
        max_bottle_tilt_deg=round(float(tilt.max()), 2),
    )
    (folder / "opening.json").write_text(json.dumps(stats, indent=2))
    print(folder, stats)
    return stats


if __name__ == "__main__":
    from agent.panda_lab.bottles import Bottle

    for folder in map(Path, sys.argv[1:]):
        fixture = folder / "fixture.json"
        bottle = Bottle(**json.loads(fixture.read_text())) if fixture.exists() else None
        model, _ = build_oak(threaded=True, bottle=bottle)
        grade(folder, model)
