"""Depth-only cap proposal and observation-only release evidence."""

import ctypes as ct
from functools import lru_cache
import cv2
import numpy as np
from agent.platforms.skill_runner import _lib


def detect_cap(depth, height, focal):
    """Find a compact flat top with a wider, lower shoulder. Reject ambiguous scenes."""
    h, w = depth.shape
    z = (height - depth).astype(np.float32)
    peaks = (
        (z > 0.09)
        & (z < 0.36)
        & (z >= cv2.dilate(z, np.ones((11, 11), np.uint8)) - 0.002)
    )
    _, labels, stats, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    candidates = []
    for i, (_, _, width, length, count) in enumerate(stats[1:], 1):
        if (
            count < 40
            or count < 0.58 * width * length
            or min(width, length) < 0.72 * max(width, length)
        ):
            continue
        u, v = centers[i]
        d = float(np.median(depth[labels == i]))
        diameter = max(width, length) * d / focal
        if not 0.018 < diameter < 0.053:
            continue
        y, x = np.ogrid[:h, :w]
        radius = np.hypot(x - u, y - v) / max(width, length)
        ring = depth[(radius > 0.60) & (radius < 0.91)] - d
        if len(ring) and np.mean((ring > 0.012) & (ring < 0.115)) > 0.28:
            candidates.append(
                [
                    (u - (w - 1) / 2) * d / focal,
                    ((h - 1) / 2 - v) * d / focal,
                    height - d,
                ]
            )
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one cap, found {len(candidates)}")
    return np.array(candidates[0])


def validate_recentered_cap(prev_top, new_top, max_drop_m=0.015):
    """Reject a rescanned peak that dropped more than cap height (uncapped bottle neck)."""
    delta = np.asarray(new_top, dtype=float) - np.asarray(prev_top, dtype=float)
    if float(delta[2]) < -float(max_drop_m):
        raise RuntimeError("Cap missing after retract")
    return delta


@lru_cache
def probe_fn():
    fn = _lib().fulcrum_cap_probe
    fn.argtypes = [ct.c_double] * 5
    fn.restype = ct.c_int
    return fn
