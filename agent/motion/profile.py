"""Cross-robot workspace checks over recorded motion traces."""
import numpy as np

from .schema import require, vec


def screen_profile(trace, profile, table_origin, rotation):
    """Non-actuating screen of recorded sweep points in another base frame.

    The caller supplies the calibrated rigid transform from simulation world
    to target base, in metres. No driver connection, IK or safety approval.
    """
    R = np.asarray(rotation, dtype=float)
    t = np.asarray(table_origin, dtype=float)
    require(
        R.shape == (3, 3)
        and t.shape == (3,)
        and np.isfinite(t).all()
        and np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        and abs(np.linalg.det(R) - 1) < 1e-6,
        "CalibrationRequired",
    )
    lo = np.asarray(profile.workspace_min_m)
    hi = np.asarray(profile.workspace_max_m)
    require(
        lo.shape == hi.shape == (3,)
        and np.isfinite([lo, hi]).all()
        and np.all(lo < hi),
        "InvalidProfile",
    )
    checked = 0
    violations = []
    for i, op in enumerate(trace):
        for sweep in op["sweeps"]:
            if not sweep["ok"]:
                continue
            for j, point in enumerate(sweep["path"]):
                require(vec(point, 3), "InvalidPoint")
                p = R @ point + t
                checked += 1
                if (p < lo).any() or (p > hi).any():
                    violations.append(dict(operation=i, point=j, xyz=p.tolist()))
    return dict(
        profile=profile.name,
        points=checked,
        outside=violations,
        within_bounds=bool(checked and not violations),
    )
