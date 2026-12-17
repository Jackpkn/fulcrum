from types import SimpleNamespace
import numpy as np
import pytest

from agent.platforms.release_view import measure_lid
from agent.platforms.skill_runner import _read_tags
from agent.platforms.libero_contact_skills import execute_pull_articulated


def test_round_top_needs_both_appearance_and_wall():
    support = dict(
        pos_world=[0, 0, 0.08], half_extents=[0.09, 0.08, 0.08], mean_rgb=[0.7] * 3
    )
    item = dict(half_extents=[0.03, 0.03, 0.05], mean_rgb=[0.2] * 3)
    x, y = np.mgrid[-0.03:0.03:0.001, -0.03:0.03:0.001]
    disk = np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.1)]
    disk = disk[np.linalg.norm(disk[:, :2], axis=1) < 0.03]
    angles = np.linspace(0, 2 * np.pi, 200)
    wall = np.c_[
        0.08 * np.sin(angles), 0.08 * np.cos(angles), np.full(len(angles), 0.16)
    ]
    cloud = np.vstack([wall, disk])
    rgb = np.full_like(cloud, 51)
    base, object_pos = measure_lid(cloud, rgb, support, item)
    assert object_pos == pytest.approx([0, 0, 0.05], abs=0.002)
    assert measure_lid(disk, rgb[: len(disk)], support, item) is None
    assert measure_lid(cloud, np.full_like(rgb, 170), support, item) is None
    assert measure_lid(wall, rgb[: len(wall)], support, item) is None


def test_wrist_evidence_only_for_matching_release():
    def tag(x, status):
        return dict(pos_world=[x, 0, 0], half_extents=[0.05] * 3, visibility=status)

    live = dict(item=tag(0.4, "Merged"), base=tag(0, "Merged"))
    a = SimpleNamespace(_tags=live)
    ctx = dict(release_view=dict(item=tag(0, "Visible"), base=tag(0, "Visible")))
    query = dict(labels=["item", "base"])
    result = _read_tags(a, query, ctx)
    assert result["tags"][0]["pos_world"][0] == 0
    assert live["item"]["visibility"] == "Merged"
    # A second check must not count the same wrist frame as new evidence.
    assert _read_tags(a, query, ctx)["tags"][0]["visibility"] == "Merged"
    ctx["release_view"] = dict(item=tag(0, "Visible"), base=tag(0, "Visible"))
    live["base"] = tag(0.1, "Visible")
    assert _read_tags(a, query, ctx)["tags"][0]["visibility"] == "Merged"
    live["base"] = tag(0, "Visible")
    live["item"] = tag(0.4, "Visible")
    assert _read_tags(a, query, ctx)["tags"][0]["pos_world"][0] == 0.4


def test_no_drawer_pull_while_carrying():
    assert (
        execute_pull_articulated(SimpleNamespace(_held_label="cup"), {})["fault"][
            "kind"
        ]
        == "GripperBusy"
    )


def test_nested_rims_need_two_separate_surfaces():
    from agent.platforms.release_view import measure_nested_rims

    base = dict(pos_world=[0, 0, 0.01], half_extents=[0.07, 0.07, 0.01])
    item = dict(half_extents=[0.05, 0.05, 0.025])
    angle = np.linspace(-np.pi, np.pi, 240)

    def ring(r, h):
        return np.c_[r * np.cos(angle), r * np.sin(angle), np.full(240, h)]

    plate = ring(0.07, 0.019)
    bowl = ring(0.05, 0.06)
    assert measure_nested_rims(np.vstack([plate, bowl]), base, item)
    assert measure_nested_rims(plate, base, item) is None
    assert measure_nested_rims(bowl, base, item) is None
    assert (
        measure_nested_rims(np.vstack([plate, bowl + [0.13, 0, 0]]), base, item) is None
    )


def test_second_measurement_requires_fresh_wrist_fit(monkeypatch):
    def tag(status):
        return dict(pos_world=[0., 0., 0.], half_extents=[.05]*3, visibility=status)

    frames = [dict(item=tag("Visible"), base=tag("Visible")), None]
    a = SimpleNamespace(_tags=dict(item=tag("Merged"), base=tag("Visible")),
                        _capture_masked_wrist_rgbd=lambda: None)
    ctx = dict(release_subject="item")

    def capture(adapter, label, *, support_label):
        assert (label, support_label) == ("item", "base")
        return frames.pop(0)

    monkeypatch.setattr("agent.platforms.release_view.release_view", capture)
    query = dict(labels=["item", "base"])
    assert _read_tags(a, query, ctx)["tags"][0]["visibility"] == "Visible"
    assert _read_tags(a, query, ctx)["tags"][0]["visibility"] == "Merged"
    assert not frames
