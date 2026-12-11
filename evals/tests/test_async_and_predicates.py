"""Unit tests for 3D scene predicates, SO(3) wrist tilt geometry, visual signatures, and LIBERO bridge."""

from __future__ import annotations

import math

import numpy as np

from evals.native_core import (
    build_ee_rot,
    compute_visual_sig as compute_visual_sig_py,
    so3_rot_error,
)
from evals.scene_predicates import (
    compute_containment_relations,
    enrich_world_state,
    format_stateless_snapshot,
)


def test_3d_containment_predicates_and_stateless_snapshot() -> None:
    world = {
        "task": "put soup in basket and mug on plate",
        "table_z": 0.42,
        "total_steps": 120,
        "telemetry": {"ee_pos": [0.0, 0.0, 0.7], "ee_yaw_rad": 1.57, "gripper_closed": False, "jaw_width_m": 0.08},
        "objects": [
            {
                "label": "basket",
                "track_id": 1,
                "pos_world": [0.0, 0.24, 0.50],
                "half_extents": [0.09, 0.08, 0.08],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": True,
            },
            {
                "label": "soup",
                "track_id": 2,
                "pos_world": [0.01, 0.25, 0.47],
                "half_extents": [0.03, 0.03, 0.045],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": False,
            },
            {
                "label": "plate",
                "track_id": 3,
                "pos_world": [0.15, 0.00, 0.435],
                "half_extents": [0.07, 0.07, 0.015],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": True,
            },
            {
                "label": "mug",
                "track_id": 4,
                "pos_world": [0.15, 0.00, 0.51],
                "half_extents": [0.04, 0.04, 0.06],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": True,
            },
            {
                "label": "pudding",
                "track_id": 5,
                "pos_world": [0.15, 0.13, 0.44],
                "half_extents": [0.04, 0.025, 0.02],
                "quat_world": [1.0, 0.0, 0.0, 0.0],
                "is_container": False,
            },
        ],
        "clusters": [],
        "success": False,
    }
    rels = {r["subject"]: r for r in compute_containment_relations(world["objects"], table_z=0.42)}
    assert rels["soup"]["relation"] == "INSIDE" and rels["soup"]["target"] == "basket"
    assert rels["mug"]["relation"] == "ON" and rels["mug"]["target"] == "plate"
    assert rels["pudding"]["relation"] == "ON_TABLE" and "right_of plate" in rels["pudding"]["text"]

    snap = format_stateless_snapshot(world, goal=world["task"], recent_reports=["OK carry soup -> basket"])
    assert "CONTAINMENT" in snap
    assert "soup" in snap and "INSIDE basket" in snap
    assert "mug" in snap and "ON plate" in snap
    assert "GRIPPER: EMPTY / OPEN (80.0mm)" in snap

    # Closed gripper with empty jaws (<= 2mm, e.g. after push) must report EMPTY / CLOSED, NOT holding!
    closed_empty = enrich_world_state(
        {"telemetry": {"gripper_closed": True, "jaw_width_m": 0.0005}, "objects": []}
    )
    assert closed_empty["gripper_state"]["holding"] is False
    assert "EMPTY / CLOSED" in closed_empty["gripper_state"]["text"]
    closed_holding = enrich_world_state(
        {"telemetry": {"gripper_closed": True, "jaw_width_m": 0.032}, "objects": []}
    )
    assert closed_holding["gripper_state"]["holding"] is True


def test_so3_wrist_tilt_geometry_0_to_90_degrees() -> None:
    # At tilt=0, tool Z axis (3rd column) points straight down [0, 0, -1] for any yaw.
    r0 = build_ee_rot(yaw_rad=0.0, tilt_deg=0.0)
    r_yaw90 = build_ee_rot(yaw_rad=math.pi / 2.0, tilt_deg=0.0)
    assert np.allclose(r0[:, 2], [0.0, 0.0, -1.0], atol=1e-5)
    assert np.allclose(r_yaw90[:, 2], [0.0, 0.0, -1.0], atol=1e-5)

    # At tilt=90 toward +Y (tilt_dir=pi/2), tool Z axis points purely horizontally along +Y!
    r90 = build_ee_rot(yaw_rad=0.0, tilt_deg=90.0, tilt_dir_rad=math.pi / 2.0)
    assert np.allclose(r90[:, 2], [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(r90.T @ r90, np.eye(3), atol=1e-6)

    # Pure tilt SO(3) error from r0 -> r90 has exact geodesic magnitude pi/2 around -X.
    err = so3_rot_error(r90, r0)
    assert abs(float(np.linalg.norm(err)) - math.pi / 2.0) < 1e-4
    assert float(np.linalg.norm(so3_rot_error(r90, r90))) < 1e-6


def test_rgb_visual_sig_separates_identical_size_different_color() -> None:
    he = [0.032, 0.032, 0.046]
    red_a = compute_visual_sig_py([0.4, -0.2, 0.05], he, [0.88, 0.16, 0.14])
    red_shifted_light = compute_visual_sig_py([0.4, 0.25, 0.05], he, [0.84, 0.18, 0.16])
    blue_same_size = compute_visual_sig_py([0.4, -0.2, 0.05], he, [0.14, 0.25, 0.86])

    d_same = float(np.linalg.norm(red_a - red_shifted_light))
    d_diff = float(np.linalg.norm(red_a - blue_same_size))
    assert d_same < 0.015, f"same red object under lighting drift drifted too far: {d_same}"
    assert d_diff > 0.10, f"identical-size red vs blue must separate clearly: {d_diff}"


def test_gymnasium_bridge_maps_gym_import_without_legacy_package() -> None:
    import sys

    from evals.libero.libero_adapter import _bridge_gymnasium_for_libero

    prev = sys.modules.pop("gym", None)
    try:
        _bridge_gymnasium_for_libero()
        import gym  # type: ignore[import-not-found]

        assert gym.__name__ == "gymnasium"
    finally:
        if prev is not None:
            sys.modules["gym"] = prev
        else:
            sys.modules.pop("gym", None)
