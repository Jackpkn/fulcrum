"""Unanchored garment variations for the parallel-jaw workcell."""

import numpy as np


def tailor(mesh, rng):
    """Shape the flat pattern before physics computes its rest lengths."""
    xyz = np.fromstring(mesh.get("point"), sep=" ").reshape(-1, 3)
    x, y, z = xyz.T
    width, length = rng.uniform(0.86, 1.09, 2)
    flare, sleeve, slope = (
        rng.uniform(-0.09, 0.09),
        rng.uniform(0.64, 1.20),
        rng.uniform(0.08, 0.41),
    )
    side = np.sign(x)
    arm = np.maximum(np.abs(x) - 0.112, 0)
    body = np.clip((0.06 - y) / 0.21, 0, 1)
    # Taper the cuffs, slope the shoulders and round the neckline.
    y -= arm * slope + (y - 0.105) * arm * 2.4
    y -= 0.012 * np.exp(-((x / 0.04) ** 2)) * np.clip((y - 0.108) / 0.026, 0, 1)
    x += side * arm * (sleeve - 1)
    x *= width * (1 + flare * body)
    y *= length
    z *= rng.uniform(0.42, 0.94)
    mesh.set("point", " ".join(map(str, xyz.ravel())))
    mesh.find("contact").set("friction", f"{rng.uniform(.68, 1.02)} .001 .0001")
