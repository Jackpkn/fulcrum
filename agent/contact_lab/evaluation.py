"""Independent outcome checks using measured states after the controller stops."""

import numpy as np


def score(lab, trace, plan):
    phase = trace[-1]["phase"]
    peak = max(max(r["loads"]) for r in trace)
    if lab.task == "egg":
        h = min(r["height"] for r in trace[-100:])
        return dict(
            success=phase == "held"
            and len(trace) >= 100
            and min(min(r["loads"]) for r in trace[-100:]) > 0.05
            and h >= plan["travel"] - 0.005
            and peak < 1.6,
            min_hold_m=h,
            peak_pad_N=peak,
            estimated_mass_g=trace[-1]["mass_g"],
        )
    if lab.task == "bottle":
        a = lab.sense()["angle"]
        drop = -float(lab.d.joint("drop").qpos[0])
        return dict(
            success=phase == "released"
            and 6.24 < a < 6.30
            and 0.0098 < drop < 0.0102
            and max(lab.sense()["loads"]) < 0.05,
            turn_rad=a,
            drop_m=drop,
            peak_torque_Nm=max(abs(r["torque"]) for r in trace),
            peak_pad_N=peak,
        )
    grid = lab.d.flexvert_xpos[:165].reshape(11, 15, 3)
    errors = np.linalg.norm(grid[:, :7, :2] - grid[:, 14:7:-1, :2], axis=2)
    alignment = float(errors.mean())
    height = float(grid[:, :, 2].max())
    drift = float(abs(grid[:, -1, 1] - 0.168).mean())
    sleeve_drift = 0.0
    if lab.scene == "shirt":
        sleeves = lab.d.flexvert_xpos[165:]
        rest = np.array(
            [(x * 0.024, y * 0.024) for x in (-8, -7, -6, 6, 7, 8) for y in range(3, 8)]
        )
        sleeve_drift = float(np.linalg.norm(sleeves[:, :2] - rest, axis=1).max())
        height = max(height, float(sleeves[:, 2].max()))
    return dict(
        sleeve_drift_m=sleeve_drift,
        success=phase == "settled"
        and sleeve_drift < 0.035
        and alignment < 0.025
        and height < 0.035
        and drift < 0.035
        and not lab.d.eq_active[:2].any(),
        mean_pair_error_m=alignment,
        peak_height_m=height,
        far_edge_drift_m=drift,
    )
