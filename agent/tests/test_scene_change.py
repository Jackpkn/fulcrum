"""Where did the object go? Before/after depth evidence on analytically rendered box scenes."""

from __future__ import annotations

import numpy as np
import pytest

from agent.plan_versioning import PlanStamp, find_stale_references, snapshot_object_states
from agent.platforms.base import RgbdFrame
from agent.platforms.scene_change import SceneRef, Unmoved, arrival
from agent.scene_predicates import pose_known

NO_ROBOT = np.zeros((0, 7))
SIZE, FOCAL = 384, 480.0  # about 2 mm per depth sample, as on the evaluated cameras
CAM = np.array([0.0, -0.75, 0.75])
_FWD = np.array([0.0, 1.0, -1.0]) / np.sqrt(2.0)
_RIGHT = np.array([1.0, 0.0, 0.0])
ROT = np.stack([_RIGHT, np.cross(_RIGHT, _FWD), -_FWD], axis=1)

ITEM = {"pos_world": [-0.18, 0.0, 0.03], "half_extents": [0.03, 0.03, 0.03], "quat_world": [1.0, 0, 0, 0]}
TRAY = {"pos_world": [0.15, 0.0, 0.005], "half_extents": [0.07, 0.07, 0.005], "quat_world": [1.0, 0, 0, 0]}
BIN = {"pos_world": [0.15, 0.0, 0.08], "half_extents": [0.07, 0.07, 0.08], "quat_world": [1.0, 0, 0, 0]}
BIN_WALLS = [
    ([0.15, -0.065, 0.08], [0.07, 0.005, 0.08]),
    ([0.15, 0.065, 0.08], [0.07, 0.005, 0.08]),
    ([0.085, 0.0, 0.08], [0.005, 0.07, 0.08]),
    ([0.215, 0.0, 0.08], [0.005, 0.07, 0.08]),
]


def box(tag, at=None):
    return (list(at or tag["pos_world"]), tag["half_extents"])


def render(boxes, cam=CAM) -> RgbdFrame:
    """Depth of a table at z=0 and axis-aligned boxes, by ray/slab intersection."""
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    c = SIZE / 2
    rays = np.stack([(u - c) / FOCAL, (c - v) / FOCAL, -np.ones_like(u, dtype=float)], -1) @ ROT.T
    depth = np.where(rays[..., 2] < 0, -cam[2] / np.minimum(rays[..., 2], -1e-9), np.inf)
    for center, half in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (np.array(center) - half - cam) / rays
            b = (np.array(center) + half - cam) / rays
        near, far = np.nanmax(np.minimum(a, b), -1), np.nanmin(np.maximum(a, b), -1)
        depth = np.where((near <= far) & (near > 0) & (near < depth), near, depth)
    return RgbdFrame("agentview", np.zeros((SIZE, SIZE, 3), np.uint8), depth.astype(np.float32),
                     FOCAL, FOCAL, c, c, -1.0, tuple(cam), tuple(ROT.reshape(-1)))


def moved(before, after, target, robot_after=NO_ROBOT, release=(0.15, 0.0, 0.02)):
    ref = SceneRef(render(before), NO_ROBOT, dict(ITEM), dict(target), 0.0)
    return arrival(ref, render(after), robot_after, release)


def test_item_seen_on_the_target_is_an_arrival_at_its_measured_place():
    got = moved([box(ITEM), box(TRAY)], [box(ITEM, [0.15, 0.0, 0.04]), box(TRAY)], TRAY)
    assert got and got["seen"]
    assert np.linalg.norm(np.subtract(got["at"][:2], [0.15, 0.0])) < 0.03


def test_item_that_never_left_is_not_an_arrival():
    assert moved([box(ITEM), box(TRAY)], [box(ITEM), box(TRAY)], TRAY) is None


def test_item_pushed_or_knocked_beside_its_old_place_is_not_an_arrival():
    for at in ([-0.15, 0.0, 0.03], [-0.05, 0.0, 0.03]):
        assert moved([box(ITEM), box(TRAY)], [box(ITEM, at), box(TRAY)], TRAY) is None


def test_item_dropped_just_outside_the_target_is_not_an_arrival():
    assert moved([box(ITEM), box(TRAY)], [box(ITEM, [0.15, -0.12, 0.03]), box(TRAY)], TRAY) is None


def test_item_hidden_by_the_container_wall_is_a_hidden_arrival():
    # Low item against the near wall: the wall hides it, and it appeared nowhere else.
    low = dict(ITEM, pos_world=[-0.18, 0.0, 0.01], half_extents=[0.03, 0.02, 0.01])
    ref = SceneRef(render([box(low), *BIN_WALLS]), NO_ROBOT, low, dict(BIN), 0.0)
    after = render([box(low, [0.15, -0.03, 0.01]), *BIN_WALLS])
    got = arrival(ref, after, NO_ROBOT, (0.15, -0.03, 0.05))
    assert got and not got["seen"]


def test_item_that_vanished_over_an_open_tray_is_not_an_arrival():
    # Nothing could hide it there, so its absence contradicts the placement.
    assert moved([box(ITEM), box(TRAY)], [box(TRAY)], TRAY) is None


def test_release_outside_the_container_cannot_be_a_hidden_arrival():
    assert moved([box(ITEM), *BIN_WALLS], BIN_WALLS, BIN, release=(0.15, 0.2, 0.05)) is None


@pytest.mark.parametrize("release", [(0.15, -0.03, 0.17), (0.15, -0.065, 0.05)])
def test_an_unseen_item_must_have_been_let_go_between_the_walls(release):
    # From above the rim, or on a wall, it may as well have fallen behind the bin.
    low = dict(ITEM, pos_world=[-0.18, 0.0, 0.01], half_extents=[0.03, 0.02, 0.01])
    ref = SceneRef(render([box(low), *BIN_WALLS]), NO_ROBOT, low, dict(BIN), 0.0)
    after = render([box(low, [0.15, 0.09, 0.01]), *BIN_WALLS])
    assert arrival(ref, after, NO_ROBOT, release) is None


def test_the_arm_in_the_line_of_sight_does_not_hide_an_item():
    arm = ([0.15, -0.2, 0.22], [0.08, 0.02, 0.08])
    capsule = np.array([[0.07, -0.2, 0.22, 0.23, -0.2, 0.22, 0.11]])
    ref = SceneRef(render([box(ITEM), box(TRAY)]), NO_ROBOT, dict(ITEM), dict(TRAY), 0.0)
    assert arrival(ref, render([box(TRAY), arm]), capsule, (0.15, 0.0, 0.005)) is None


@pytest.mark.parametrize(
    "after",
    [
        [box(ITEM, [0.15, 0.0, 0.18]), box(TRAY)],  # far above the tray
        [box(ITEM, [0.15, -0.066, 0.04]), box(TRAY)],  # balanced on its edge
        [([0.15, 0.0, 0.03], [0.08, 0.08, 0.03])],  # the tray is gone, something larger is there
        [box(ITEM, [0.15, 0.0, 0.03])],  # the tray was knocked away
    ],
)
def test_a_surface_that_is_not_the_item_resting_on_the_target_is_not_an_arrival(after):
    assert moved([box(ITEM), box(TRAY)], after, TRAY) is None


def test_an_object_too_thin_to_be_missed_is_never_called_unmoved():
    # Taking away a 5 mm card changes the depth by less than the detection limit.
    card, shelf = dict(TRAY, pos_world=[0.15, 0.0, 0.0425], half_extents=[0.05, 0.05, 0.0025]), (
        [0.15, 0.0, 0.02], [0.1, 0.1, 0.02])
    memory = Unmoved()
    memory.update({"card": dict(card)}, render([box(card), shelf]), NO_ROBOT, 0.0)
    assert memory.update({"card": dict(card, visibility="Occluded")}, render([shelf]), NO_ROBOT, 0.0) == {}


def test_labelling_one_object_keeps_the_memory_of_the_others():
    memory = Unmoved()
    memory.remember("tray", dict(TRAY), render([box(TRAY)]), NO_ROBOT, 0.0)
    memory.remember("item", dict(ITEM), render([box(ITEM)]), NO_ROBOT, 0.0)
    assert memory.update({"tray": dict(TRAY, visibility="Occluded")}, render([box(TRAY)]), NO_ROBOT, 0.0)


def nudged(boxes, dx):
    return [([c[0] + dx, *c[1:]], h) for c, h in boxes]


def test_a_target_nudged_by_the_landing_still_shows_the_arrival():
    assert moved([box(ITEM), box(TRAY)], nudged([box(ITEM, [0.15, 0.0, 0.04]), box(TRAY)], 0.006), TRAY)["seen"]
    low = dict(ITEM, pos_world=[-0.18, 0.0, 0.01], half_extents=[0.03, 0.02, 0.01])
    ref = SceneRef(render([box(low), *BIN_WALLS]), NO_ROBOT, low, dict(BIN), 0.0)
    after = render(nudged([box(low, [0.15, -0.03, 0.01]), *BIN_WALLS], 0.006))
    got = arrival(ref, after, NO_ROBOT, (0.15, -0.03, 0.05))
    assert got and not got["seen"]


def test_a_thin_item_lying_outside_is_never_taken_for_an_outline():
    pen = dict(ITEM, pos_world=[-0.18, 0.0, 0.005], half_extents=[0.06, 0.005, 0.005])
    ref = SceneRef(render([box(pen), *BIN_WALLS]), NO_ROBOT, pen, dict(BIN), 0.0)
    after = render([box(pen, [0.0, -0.1, 0.005]), *nudged(BIN_WALLS, 0.006)])
    assert arrival(ref, after, NO_ROBOT, (0.15, -0.03, 0.05)) is None


def test_robot_pixels_are_neither_arrival_nor_departure():
    arm = ([0.0, 0.05, 0.25], [0.02, 0.02, 0.02])
    capsule = np.array([[0.0, 0.05, 0.25, 0.0, 0.05, 0.2501, 0.04]])
    after = [box(ITEM, [0.15, 0.0, 0.04]), box(TRAY), arm]
    before = [box(ITEM), box(TRAY)]
    assert moved(before, after, TRAY) is None
    assert moved(before, after, TRAY, robot_after=capsule)["seen"]


def test_a_moved_camera_or_unseen_source_gives_no_evidence():
    ref = SceneRef(render([box(ITEM), box(TRAY)]), NO_ROBOT, dict(ITEM), dict(TRAY), 0.0)
    after = [box(ITEM, [0.15, 0.0, 0.04]), box(TRAY)]
    assert arrival(ref, render(after, cam=CAM + [0.02, 0, 0]), NO_ROBOT, (0.15, 0.0, 0.02)) is None
    blind = SceneRef(render([box(TRAY)]), NO_ROBOT, dict(ITEM), dict(TRAY), 0.0)
    assert arrival(blind, render(after), NO_ROBOT, (0.15, 0.0, 0.02)) is None


@pytest.mark.parametrize(
    ("after", "slide"),
    [
        ([box(TRAY)], 0.0),
        ([box(TRAY), box(ITEM, [0.25, 0.0, 0.03])], 0.0),  # touched by a neighbour
        ([box(TRAY), box(ITEM, [0.15, 0.0, 0.04])], 0.0),  # loaded
        ([box(TRAY, [0.16, 0.0, 0.005])], 0.01),  # nudged
        ([box(TRAY, [0.16, 0.0, 0.005]), box(ITEM, [0.16, 0.0, 0.04])], 0.01),  # nudged by its load
        ([box(TRAY, [0.21, 0.0, 0.005])], None),  # carried off
        ([], None),  # taken
        ([([0.15, -0.02, 0.1], [0.12, 0.12, 0.1])], None),  # fully covered: unknown is not still
    ],
)
def test_an_object_stays_known_only_while_its_own_pixels_persist(after, slide):
    memory = Unmoved()
    memory.update({"tray": dict(TRAY, visibility="Visible")}, render([box(TRAY)]), NO_ROBOT, 0.0)
    tags = {"tray": dict(TRAY, visibility="Merged")}
    kept = memory.update(tags, render(after), NO_ROBOT, 0.0)
    if slide is None:
        assert kept == {}
    else:
        assert np.linalg.norm(np.subtract(kept["tray"], TRAY["pos_world"]) - [slide, 0, 0]) < 0.006


def test_an_object_labelled_before_it_was_ever_tracked_is_remembered():
    memory = Unmoved()
    memory.update({"tray": dict(TRAY)}, render([box(TRAY)]), NO_ROBOT, 0.0)
    assert memory.update({"tray": dict(TRAY, visibility="Occluded")}, render([box(TRAY)]), NO_ROBOT, 0.0)


def test_a_plan_survives_a_neighbour_touching_an_unmoved_support():
    def world(**extra):
        return {"objects": [{"label": "plate", "pos_world": [0, 0, 0], "half_extents": [0.1, 0.1, 0.01], **extra}]}

    stamp = PlanStamp(1, snapshot_object_states(world(visibility="Visible"), ["plate"]))
    lost = world(visibility="Merged")
    kept = world(visibility="Merged", unmoved=True)
    assert find_stale_references(stamp, lost, ["plate"], pose_tolerance_m=0.02)
    assert not find_stale_references(stamp, kept, ["plate"], pose_tolerance_m=0.02)


def test_an_unmoved_object_can_be_aimed_at_but_not_grasped():
    from types import SimpleNamespace

    from agent.platforms.libero_pick_skill import execute_pick

    tag = dict(TRAY, visibility="Merged", unmoved=True)
    assert pose_known(tag) and not pose_known(dict(tag, unmoved=False))
    adapter = SimpleNamespace(_tags={"tray": tag})
    assert execute_pick(adapter, {"label": "tray"})["fault"]["kind"] == "TrackingLost"
