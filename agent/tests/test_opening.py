"""The opening between a receptacle's walls, measured from what a tilted camera can see."""

import math

import numpy as np

from agent.platforms.opening import measure_opening

TABLE = 0.88


def _box_points(x, y, z, step=0.003):
    """Points on every face of an axis-aligned block."""
    axes = [np.arange(lo, hi + step / 2, step) for lo, hi in (x, y, z)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    lo, hi = np.array([a[0] for a in axes]), np.array([a[-1] for a in axes])
    return grid[np.any((grid <= lo + 1e-9) | (grid >= hi - 1e-9), axis=1)]


def _slot(floor=True, low_front=True):
    """A 56 x 124 mm slot; the front wall is lower than the others when `low_front`."""
    front = 0.05 if low_front else 0.15
    parts = [
        _box_points((0.028, 0.034), (-0.068, 0.068), (TABLE, TABLE + front)),
        _box_points((-0.034, -0.028), (-0.068, 0.068), (TABLE, TABLE + 0.15)),
        _box_points((-0.034, 0.034), (0.062, 0.068), (TABLE, TABLE + 0.15)),
        _box_points((-0.034, 0.034), (-0.068, -0.062), (TABLE, TABLE + 0.15)),
    ]
    if floor:
        parts.append(_box_points((-0.028, 0.028), (-0.062, 0.062), (TABLE + 0.008, TABLE + 0.010)))
    return np.concatenate(parts)


def _turn(points, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def _check(points, yaw, start):
    found = measure_opening(points, [*start, TABLE + 0.07], [0.05, 0.05, 0.05], TABLE)
    assert found is not None
    assert np.allclose(found["center_xy"], 0.0, atol=0.006)
    half, turn = sorted(found["half_extents_xy"]), found["yaw_rad"]
    assert np.allclose(half, [0.028, 0.062], atol=0.006)
    off = (turn - yaw) if found["half_extents_xy"][0] < found["half_extents_xy"][1] else (turn - yaw + math.pi / 2)
    assert abs(math.sin(off)) < math.sin(math.radians(4))


def test_a_slot_with_a_lower_front_wall_is_measured_at_any_angle():
    for yaw in (0.0, 0.35, 1.2):
        _check(_turn(_slot(), yaw), yaw, (0.0, 0.0))


def test_a_target_on_the_divider_still_finds_the_slot():
    _check(_slot(), 0.0, (-0.026, 0.01))


def test_a_floor_hidden_behind_a_tall_wall_falls_back_to_the_table():
    _check(_slot(floor=False, low_front=False), 0.0, (0.0, 0.0))


def test_an_open_side_or_no_walls_is_not_an_opening():
    slot = _slot()
    assert measure_opening(slot[slot[:, 0] < 0.027], [0, 0, TABLE + 0.07], [0.05] * 3, TABLE) is None
    assert measure_opening(np.zeros((0, 3)), [0, 0, TABLE + 0.07], [0.05] * 3, TABLE) is None
