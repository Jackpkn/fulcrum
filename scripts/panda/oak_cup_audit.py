"""Replay saved states for scoring only. Object names stay outside the planner."""

import json
import sys
from pathlib import Path
import numpy as np
import mujoco as mj
from agent.panda_lab.oak import build_oak


def audit(folder):
    m, d = build_oak()
    frames = np.load(folder / "frames.npy")
    log = json.loads((folder / "log.json").read_text())
    names = [
        "terracotta_mug",
        "cardboard_cube_box",
        "silver_wire_basket",
        "pepsi_bottle",
        "clear_glass_jar",
        "red_soda_can",
    ]
    poses = []
    for q in frames:
        d.qpos[:] = q
        mj.mj_forward(m, d)
        poses.append([d.body(n).xpos.copy() for n in names])
    a = np.array(poses)
    relative = (a[-1, 0] - a[-1, 1]) * 1000
    delta = (a[-1] - a[0]) * 1000
    drift = np.linalg.norm((a[-20:, 0] - a[-1, 0]) * 1000, axis=1).max()
    tilt = np.degrees(np.arccos(np.clip(d.body(names[0]).xmat[8], -1, 1)))
    result = dict(
        lift_mm=round(1000 * float(np.max(a[:, 0, 2] - a[0, 0, 2])), 1),
        cup_from_box_mm=relative.round(1).tolist(),
        motion_mm=dict(zip(names, delta.round(1).tolist())),
        tilt_deg=round(float(tilt), 2),
        drift_last_second_mm=round(float(drift), 3),
        contacts=log["contacts"],
        status=log["status"],
    )
    print(result)
    (folder / "audit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
