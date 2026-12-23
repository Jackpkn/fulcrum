"""Measure the free opening of a receptacle or one of its compartments from a depth frame.

Everything standing above the opening's floor is a wall, whatever its height, so stepped rims and
dividers need no special case. The opening is the largest empty rectangle around the target point.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

WALL_RISE_M = 0.03  # a surface this far above the lowest visible interior surface is a wall
REACH_M = 0.20  # an opening's walls lie within this distance of its centre
STEP_M = 0.002
MIN_FLOOR_POINTS = 20
MIN_WALL_POINTS = 3  # depth speckle is not a wall
SEED_HALF_M = 0.006
SEED_SHIFT_M = 0.018  # a region's centre may sit on the wall it was seen against
YAW_COARSE = np.deg2rad(np.arange(0.0, 90.0, 5.0))
YAW_FINE = np.deg2rad(np.arange(-4.0, 4.5, 1.0))


def _count(local: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> int:
    return int(np.count_nonzero(np.all((local > lo) & (local < hi), axis=1)))


def _grow(local: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Largest rectangle about the origin holding no wall; None unless walls stop all four sides."""
    lo, hi = np.full(2, -SEED_HALF_M), np.full(2, SEED_HALF_M)
    if _count(local, lo, hi) >= MIN_WALL_POINTS:
        return None
    growing = [(lo, 0, -1.0), (hi, 0, 1.0), (lo, 1, -1.0), (hi, 1, 1.0)]
    while growing:
        still = []
        for side, axis, sign in growing:
            side[axis] += sign * STEP_M
            if _count(local, lo, hi) >= MIN_WALL_POINTS:
                side[axis] -= sign * STEP_M
            elif abs(side[axis]) > REACH_M:
                return None
            else:
                still.append((side, axis, sign))
        growing = still
    return lo, hi


def _best(walls: np.ndarray, seed: np.ndarray, yaws: np.ndarray) -> tuple[float, Any] | None:
    best = None
    for yaw in yaws:
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, s], [-s, c]])
        box = _grow((walls - seed) @ rot.T)
        if box is None:
            continue
        lo, hi = box
        area = float(np.prod(hi - lo))
        if best is None or area > best[0]:
            best = (area, (float(yaw), seed + ((lo + hi) * 0.5) @ rot, (hi - lo) * 0.5))
    return best


def _largest(walls: np.ndarray, seed: np.ndarray) -> tuple[float, Any] | None:
    coarse = _best(walls, seed, YAW_COARSE)
    if coarse is None:
        return None
    fine = _best(walls, seed, coarse[1][0] + YAW_FINE)
    return coarse if fine is None or coarse[0] >= fine[0] else fine


def measure_opening(points: np.ndarray, center_xyz: Any, half_extents: Any, table_z: float) -> dict[str, Any] | None:
    """`{center_xy, half_extents_xy, yaw_rad}` of the opening about `center_xyz`; None if not enclosed."""
    center = np.asarray(center_xyz, dtype=np.float64)
    near = points[np.all(np.abs(points[:, :2] - center[:2]) <= REACH_M + 0.02, axis=1)]
    near = near[near[:, 2] > table_z - 0.01]
    inside = near[np.linalg.norm(near[:, :2] - center[:2], axis=1) <= max(0.03, min(half_extents[:2]))]
    floors = [table_z]  # the floor is never below the table, so this holds when a near wall hides it
    if len(inside) >= MIN_FLOOR_POINTS:
        floors.insert(0, float(np.percentile(inside[:, 2], 2.0)))
    for floor in floors:
        found = _enclosed(_wall_cells(near[near[:, 2] > floor + WALL_RISE_M, :2]), center[:2])
        if found is not None:
            return found
    return None


def _wall_cells(walls: np.ndarray) -> np.ndarray:
    """One point per `STEP_M` cell: a vertical face stacks many depth samples on the same spot."""
    if len(walls) == 0:
        return walls
    return (np.unique(np.floor(walls / STEP_M).astype(np.int64), axis=0) + 0.5) * STEP_M


def _enclosed(walls: np.ndarray, center: np.ndarray) -> dict[str, Any] | None:
    shifts = [(0.0, 0.0)] + [
        (r * math.cos(k * math.pi / 4), r * math.sin(k * math.pi / 4))
        for r in (SEED_SHIFT_M / 2, SEED_SHIFT_M)
        for k in range(8)
    ]
    for shift in shifts:
        seed = center + np.asarray(shift)
        found = _largest(walls, seed)
        if found is None:
            continue
        # A start beside a wall can stop early against it; the found centre is clear of every wall.
        again = _largest(walls, found[1][1])
        yaw, mid, half = max((f for f in (found, again) if f is not None), key=lambda f: f[0])[1]
        return {"center_xy": mid.tolist(), "half_extents_xy": half.tolist(), "yaw_rad": yaw}
    return None
