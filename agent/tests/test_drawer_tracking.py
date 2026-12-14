from types import SimpleNamespace

import numpy as np
import pytest

from agent.platforms.libero_pick_skill import execute_pick
from agent.platforms.libero_place_skill import execute_carry_or_insert
from agent.platforms.tag_tracker import measure_stacked_rims, reconcile_tracked_tags
from agent.scene_predicates import compute_containment_relations, evaluate_goal_ledger, format_stateless_snapshot

# A camera about 1 m from the scene with a 300 px focal length: one depth sample spans ~3 mm there.
CAMERA = dict(cam_pos=[0.6, 0.0, 1.6], fx=300.0, fy=300.0)
SAMPLE_M = 0.003


def _frame(**kw):
    return SimpleNamespace(**CAMERA, depth_m=np.ones((10, 10)), **kw)


def test_release_prior_does_not_overwrite_the_last_observation():
    tag = dict(pos_world=[0.1, -0.1, 1.09], half_extents=[0.05, 0.05, 0.026],
               _release_hint=[0.05, 0.21, 0.94])
    objects, matched = reconcile_tracked_tags({"cup": tag}, [], held_label=None, jaw_width_m=0.08)
    assert not matched and objects[0]["visibility"] == "Occluded"
    assert tag["pos_world"] == [0.1, -0.1, 1.09]
    assert "_release_hint" not in tag


@pytest.mark.parametrize("state", ["Merged", "Occluded"])
@pytest.mark.parametrize("index", [0, 1])
def test_hidden_geometry_cannot_verify_goals_or_initiate_motion(state, index):
    objects = [
        dict(label="cup", pos_world=[0, 0, 0.94], half_extents=[0.05, 0.05, 0.02]),
        dict(label="plate", pos_world=[0, 0, 0.91], half_extents=[0.07, 0.07, 0.01]),
    ]
    stale = compute_containment_relations(objects)
    assert stale[0]["relation"] == "ON"
    objects[index]["visibility"] = state
    snapshot = format_stateless_snapshot({"objects": objects}, goal="place cup")
    assert f"{objects[index]['label']}: {state} (no current visual pose)" in snapshot
    assert not any(r["relation"] == "ON" for r in compute_containment_relations(objects))
    goals = [dict(subject="cup", target="plate", relation=r) for r in ("ON", "right_of")]
    results = evaluate_goal_ledger(goals, dict(objects=objects, containment=stale))
    assert all(r["status"] == "unmet" and "not visible" in r["evidence"] for r in results)
    memory = SimpleNamespace(resolve_permanence_position=lambda *_: None)
    adapter = SimpleNamespace(_tags={o["label"]: o for o in objects}, _episodic=memory)
    label = objects[index]["label"]
    assert execute_pick(adapter, dict(label=label))["fault"]["kind"] == "TrackingLost"
    assert execute_carry_or_insert(adapter, "carry", dict(target_label=label))["fault"]["kind"] == "TrackingLost"


def test_two_depth_bands_required_for_merged_plate_and_bowl():
    plate = dict(pos_world=[0, 0, 0.91], half_extents=[0.068, 0.068, 0.01])
    bowl = dict(half_extents=[0.055, 0.055, 0.025])
    a = np.linspace(0, 2 * np.pi, 150)
    base = np.column_stack((0.068 * np.cos(a), 0.068 * np.sin(a), np.full_like(a, 0.92)))
    rim = np.column_stack((0.055 * np.cos(a) + 0.012, 0.055 * np.sin(a), np.full_like(a, 0.96)))
    for points in [base, rim, np.vstack((base, rim[:20])), np.vstack((base, rim + [0, 0, 0.12]))]:
        assert measure_stacked_rims(points, plate, bowl, SAMPLE_M) is None
    observed = measure_stacked_rims(np.vstack((base, rim)), plate, bowl, SAMPLE_M)
    assert observed is not None
    np.testing.assert_allclose(observed[1], [0.012, 0, 0.935], atol=0.001)


@pytest.mark.parametrize("height, expected", [(0.013, set()), (0.023, {"top"})])
def test_only_a_raised_stack_exposes_the_top_plate(height, expected):
    def plate(x):
        return dict(pos_world=[x, 0.0, 0.815], half_extents=[0.128, 0.128, 0.013],
                    is_container=True, is_thin_plate=True)

    tags = {"base": plate(0.0), "top": dict(plate(-0.3), _release_hint=[0.01, 0.0, 0.83])}
    stack = dict(centroid=[0.005, 0.0, 0.825], half_extents=[0.13, 0.13, height])
    _, matched = reconcile_tracked_tags(tags, [stack], held_label=None, jaw_width_m=0.08, frame=_frame())
    assert matched == expected
    if expected:
        assert tags["top"]["pos_world"][0] == 0.005
        assert tags["base"]["visibility"] == "Merged"


def test_contrast_check_rejects_empty_or_same_colored_surface(monkeypatch):
    from agent.platforms import rgbd_geometry
    from agent.platforms.tag_tracker import measure_contrasting_item

    points = np.column_stack((np.linspace(-0.08, 0.08, 100), np.zeros(100), np.full(100, 0.86)))
    monkeypatch.setattr(rgbd_geometry, "frame_points_world", lambda frame: points)
    frame = _frame(rgb=np.full((10, 10, 3), [180, 20, 20]))
    support = dict(pos_world=[0, 0, 0.84], half_extents=[0.13, 0.13, 0.01], mean_rgb=[0.9, 0.1, 0.1], chroma_std=0.02)
    item = dict(half_extents=[0.08, 0.02, 0.02], mean_rgb=[0.6, 0.5, 0.1], chroma_std=0.02)
    assert measure_contrasting_item(frame, support, item) is None
    frame.rgb[:] = [120, 100, 20]
    np.testing.assert_allclose(measure_contrasting_item(frame, support, item), [0, 0, 0.86], atol=1e-6)
    item["mean_rgb"] = support["mean_rgb"]
    assert measure_contrasting_item(frame, support, item) is None


def test_box_recovery_requires_one_fresh_match():
    from agent.platforms.libero_pick_skill import _reacquire_box
    from agent.platforms.tag_tracker import build_tag_entry

    original = dict(centroid=[0.1, -0.1, 1.09], half_extents=[0.055, 0.055, 0.026],
                    quat_world=[1, 0, 0, 0], mean_rgb=[0.3, 0.3, 0.3])
    tag = build_tag_entry(original, is_container=False, region_anchor=True)
    tag["visibility"] = "Occluded"
    fresh = dict(original, centroid=[0.11, -0.1, 1.09])
    candidates = []
    adapter = SimpleNamespace(
        _tags={"cup": tag}, _tag_boxes={"cup": (1, 2, 8, 9)},
        _last_ov_frame=_frame(),
        _rgbd=SimpleNamespace(extract_clusters=lambda *args, **kwargs: (0, candidates)),
        profile=None, _jaw_width_m=lambda: 0.08,
    )
    for candidates in ([], [fresh, original], [dict(fresh, mean_rgb=[1, 0, 0])],
                       [dict(fresh, centroid=[0.18, -0.1, 1.09])]):
        _reacquire_box(adapter, "cup")
        assert tag["visibility"] == "Occluded" and tag["pos_world"] == original["centroid"]
    candidates = [fresh]
    _reacquire_box(adapter, "cup")
    assert tag["visibility"] == "Visible" and tag["pos_world"] == fresh["centroid"]
