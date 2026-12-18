"""One-handed handle transfer using image selections in the oak tabletop view."""

import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from agent.panda_lab.oak import build_oak
from agent.panda_lab.bridge import sample
from agent.open_lab.episode import F
from .oak_insert import HEIGHT, Trial, surface, scan


def select_destination(depth, anchor, grip_offset):
    """Find observed table space for the cup and open fingers, to camera right."""
    v, u = np.indices(depth.shape)
    x = (u - 319.5) * depth / F
    y = (239.5 - v) * depth / F
    height = HEIGHT - depth
    occupied = (height > 0.004) | (~np.isfinite(depth))
    for dx in np.arange(0.18, 0.34, 0.01):
        center = anchor.copy()
        center[0] += dx
        tip = center + grip_offset
        cup = (x - center[0]) ** 2 + (y - center[1]) ** 2 < 0.056**2
        fingers = (abs(x - tip[0]) < 0.025) & (abs(y - tip[1]) < 0.066)
        if (
            not np.any(occupied & (cup | fingers))
            and np.sum(cup & (abs(height) < 0.004)) > 1800
        ):
            return center
    raise RuntimeError("No visible clear release area")


def transfer(trial, depth, cup, box, handle, offset, below):
    # Estimate the horizontal mouth center from its top band, and the
    # middle of the box's planar top from its visible depth plateau.
    center = surface(depth, cup, 26)
    anchor = surface(depth, box, 16)
    x, y = handle
    z = depth[y, x]
    end = np.array([(x - 319.5) * z / F, (239.5 - y) * z / F, HEIGHT - z])
    grip = center + offset * (end - center)
    grip[2] = center[2] - below
    dest = select_destination(depth, anchor, grip - center)
    shift = dest[:2] - center[:2]
    print(center, anchor, grip, shift, flush=True)
    target = trial.targets.copy()
    arm = trial.active
    opened = [0.036, 0.036]
    opened[arm] = 0.038
    closed = opened.copy()
    closed[arm] = 0.0
    target[arm] = grip + [0, 0, 0.12]
    trial.move("Approach", target, opened, 0.32)
    target[arm] = grip
    trial.move("Descend", target, opened, 0.13)
    trial.move("Pinch", target, closed, settle=12)
    if min(sample(trial.d)["contact"][arm]) < 0.1:
        raise RuntimeError("No stable pinch")
    target[arm, 2] += 0.055
    trial.move("Lift", target, closed, 0.17, settle=3)
    target[arm, :2] += shift
    trial.move("Transfer", target, closed, 0.18, settle=3)
    target[arm, 2] = grip[2] + 0.003
    trial.move("Lower", target, closed, 0.13, guard=True)
    trial.move("Release", trial.targets.copy(), opened)
    target[arm, 2] = trial.targets[arm, 2] + 0.16
    trial.move("Withdraw", target, opened, 0.22, settle=120)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--depth", type=Path)
    for item in ["cup", "box", "handle"]:
        p.add_argument("--" + item, type=int, nargs=2, required=True)
    p.add_argument("--offset", type=float, default=0.68)
    p.add_argument("--below", type=float, default=0.036)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    m, d = build_oak()
    m.cam("overhead").pos[:] = [0, 0, HEIGHT]
    mj.mj_step(m, d, nstep=250)
    depth = np.load(args.depth) if args.depth else scan(m, d, args.out)
    trial = Trial(m, d, args.out, active=1)
    try:
        transfer(trial, depth, args.cup, args.box, args.handle, args.offset, args.below)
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
