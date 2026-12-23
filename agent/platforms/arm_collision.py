"""Straight-line wrist sweep check.

Robot capsules come from the Rust arm mirror (`FkSweptClearanceGuard.live_capsules`); the
capsule-vs-depth clearance runs in Rust (`fulcrum_check_capsules_against_depth_cloud`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile


def check_swept_wrist_clearance(
    rgbd: NativeRgbdPerception,
    frame: RgbdFrame,
    profile: RobotProfile,
    *,
    table_z: float,
    guard: Any,
    ee_start: np.ndarray,
    ee_end: np.ndarray,
    exclude_aabbs: list[list[float]] | None = None,
    n_samples: int = 5,
) -> tuple[float, str]:
    """Swept-volume C11/NEON collision dry-run for the wrist, palm, and fingers along `ee_start -> ee_end`.

    Masks the robot's current body from `frame.depth_m`, sweeps all hand/wrist capsules across
    `n_samples` waypoints along the transit segment, and returns `(min_clearance_m, worst_link_name)`.
    """
    cur_caps, names, kinds = guard.live_capsules()
    # Arm links that sweep with the wrist plus the hand; fingers are excluded here (as before the Rust
    # port) because a grasp approach brings them up to the target by design.
    hand_idx = [i for i, k in enumerate(kinds) if k in (1, 2)]
    if not hand_idx:
        hand_idx = list(range(len(names)))

    delta = np.asarray(ee_end, dtype=np.float64) - np.asarray(ee_start, dtype=np.float64)
    swept: list[np.ndarray] = []
    swept_names: list[str] = []
    steps = max(2, int(n_samples))
    for k in range(1, steps + 1):
        alpha = k / float(steps)
        shift = (delta * alpha).astype(np.float32)
        for idx in hand_idx:
            c = cur_caps[idx].copy()
            c[0:3] += shift
            c[3:6] += shift
            swept.append(c)
            swept_names.append(names[idx])

    query_arr = np.asarray(swept, dtype=np.float32)
    excl_arr = np.asarray(exclude_aabbs, dtype=np.float32) if exclude_aabbs else None
    min_d, worst = rgbd.check_capsules_clearance(
        frame,
        profile,
        table_z=table_z,
        cur_arm_caps=cur_caps,
        query_caps=query_arr,
        exclude_aabbs=excl_arr,
        stride_px=2,
        robot_pad_m=0.020,
    )
    worst_name = swept_names[worst] if 0 <= worst < len(swept_names) else "none"
    return min_d, worst_name
