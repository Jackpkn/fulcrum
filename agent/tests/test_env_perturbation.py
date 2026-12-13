"""Unit tests for env-side robustness perturbations (pure geometry; no simulator required)."""

from __future__ import annotations

import numpy as np
import pytest

from agent.platforms.env_perturbation import (
    CAMERA_LEVELS,
    LAYOUT_MAX_OFFSET_M,
    camera_pose,
    disjoint_offsets,
    look_at,
    mat_to_quat,
    parse_perturbation,
    quat_to_mat,
)


def test_parse_accepts_kind_and_level_and_none():
    assert parse_perturbation(None) is None
    assert parse_perturbation("") is None
    spec = parse_perturbation("camera:medium")
    assert (spec.kind, spec.level, spec.label) == ("camera", "medium", "camera:medium")


@pytest.mark.parametrize("bad", ["camera", "fog:small", "camera:huge", "camera:"])
def test_parse_rejects_unknown_kind_or_level(bad):
    with pytest.raises(ValueError):
        parse_perturbation(bad)


def test_quat_matrix_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        r = quat_to_mat(q)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
        q2 = mat_to_quat(r)
        assert np.allclose(np.abs(q2 @ q), 1.0, atol=1e-9)


def test_camera_pose_identity_when_no_change():
    pos0 = np.array([0.66, 0.0, 1.61])
    pivot = np.array([0.0, 0.0, 0.88])
    quat0 = mat_to_quat(look_at(pos0, pivot))
    spec = {"distance": 1.0, "azimuth_deg": 0.0, "elevation_deg": 0.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    pos, quat = camera_pose(pos0, quat0, pivot, spec)
    assert np.allclose(pos, pos0)
    assert np.allclose(np.abs(quat @ quat0), 1.0, atol=1e-9)


@pytest.mark.parametrize("level", ["small", "medium", "large"])
def test_camera_distance_scales_offset_from_pivot(level):
    pos0 = np.array([0.66, 0.0, 1.61])
    pivot = np.array([0.0, 0.0, 0.88])
    quat0 = mat_to_quat(look_at(pos0, pivot))
    spec = CAMERA_LEVELS[level]
    pos, quat = camera_pose(pos0, quat0, pivot, spec)
    assert np.linalg.norm(pos - pivot) == pytest.approx(np.linalg.norm(pos0 - pivot) * spec["distance"], rel=1e-9)
    # The rotated camera still looks roughly at the pivot (yaw/pitch/roll add at most 10 deg here).
    fwd = -quat_to_mat(quat)[:, 2]
    to_pivot = (pivot - pos) / np.linalg.norm(pivot - pos)
    angle = np.degrees(np.arccos(np.clip(fwd @ to_pivot, -1, 1)))
    assert angle <= spec["yaw_deg"] + spec["pitch_deg"] + spec["roll_deg"] + 1e-6


def test_camera_orientation_only_keeps_position():
    pos0 = np.array([0.66, 0.0, 1.61])
    pivot = np.array([0.0, 0.0, 0.88])
    quat0 = mat_to_quat(look_at(pos0, pivot))
    spec = {"distance": 1.0, "azimuth_deg": 0.0, "elevation_deg": 0.0, "yaw_deg": 5.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    pos, quat = camera_pose(pos0, quat0, pivot, spec)
    assert np.allclose(pos, pos0)
    assert not np.allclose(np.abs(quat @ quat0), 1.0, atol=1e-6)


def test_disjoint_offsets_never_overlap_and_respect_radius():
    rng = np.random.default_rng(3)
    bodies = [
        {"name": "a", "movable": True, "spheres": np.array([[0.0, 0.0, 0.9, 0.04]])},
        {"name": "b", "movable": True, "spheres": np.array([[0.12, 0.0, 0.9, 0.04]])},
        {"name": "fixed", "movable": False, "spheres": np.array([[-0.12, 0.0, 0.9, 0.04]])},
    ]
    max_off = LAYOUT_MAX_OFFSET_M["large"]
    offs = disjoint_offsets(bodies, rng, max_off)
    assert set(offs) == {"a", "b"}
    centres = {"a": np.array([0.0, 0.0]), "b": np.array([0.12, 0.0]), "fixed": np.array([-0.12, 0.0])}
    placed = {n: centres[n] + np.array(offs[n]) for n in ("a", "b")}
    for n, (dx, dy) in offs.items():
        assert np.hypot(dx, dy) <= max_off + 1e-9
    # Moved spheres keep >= 0.08 m between centres (2 x 0.04 radius) from every other body.
    assert np.linalg.norm(placed["a"] - placed["b"]) > 0.08
    assert np.linalg.norm(placed["a"] - centres["fixed"]) > 0.08
    assert np.linalg.norm(placed["b"] - centres["fixed"]) > 0.08


def test_disjoint_offsets_is_deterministic_for_a_seed():
    bodies = [{"name": "a", "movable": True, "spheres": np.array([[0.0, 0.0, 0.9, 0.03]])}]
    a = disjoint_offsets(bodies, np.random.default_rng(7), 0.05)
    b = disjoint_offsets(bodies, np.random.default_rng(7), 0.05)
    assert a == b


def test_axis_point_nearest_projects_onto_view_axis():
    from agent.platforms.env_perturbation import axis_point_nearest

    # Identity quat: the camera looks along world -z.
    pos = np.array([0.0, 0.0, 2.0])
    point = axis_point_nearest(pos, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.3, -0.2, 0.5]))
    assert np.allclose(point, [0.0, 0.0, 0.5])
    # A target behind the camera clamps to the camera itself.
    behind = axis_point_nearest(pos, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.0]))
    assert np.allclose(behind, pos)
