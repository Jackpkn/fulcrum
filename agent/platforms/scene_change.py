"""Where did a released object go? Evidence from two depth images of the same fixed camera.

Matter is conserved: an object that left its place and is not seen anywhere else is where it was last held, if that
place can hide it. This settles placements that segmentation cannot, because an object inside a container, or
touching its support, is one cluster with it. No task truth or object model is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from agent.platforms.base import RgbdFrame
from agent.platforms.rgbd_geometry import capsule_mask, frame_points_world, frame_valid_mask, pixel_footprint_m

CHANGE_SAMPLES = 3.0  # a surface moved if its depth changed by more than this many sample spacings
ROBOT_PAD_M = 0.02  # the arm's covers extend this far beyond its collision capsules
MIN_PIXELS = 30  # fewer pixels cannot establish that a surface left or stayed
LEFT_MIN = 0.5  # share of the source's pixels that must have emptied (its old support may be nearby)
LEFT_UNSEEN_MIN = 0.9  # an unseen arrival rests on the departure alone, so that must be complete
APPEARED_MIN = 0.05  # appeared pixels, as a share of the source's, below which nothing appeared
STRAY_MAX = 0.10  # share of the appeared pixels allowed away from the target
INSET = 0.9  # the item's middle lies this far inside the target's edges; beyond, it may be caught on the rim
HIDDEN_MIN = 0.75  # share of the payload's resting volume that must be out of sight to explain its absence
SAME_MIN = 0.25  # visible unchanged share that identifies an object partly covered by its load
RECEDED_MAX = 0.05  # a rigid slide by s uncovers about 2 s / (pi r) of a disc of radius r
SLIDE_MAX_M = 0.02  # a knock beyond this needs a new observation of the object
SLIDE_STEP_M = 0.0025  # about one depth sample at table range
SLIDE_SAME_MIN = 0.5  # agreement needed to accept a displaced pose
SLIDE_POINTS = 400


def _points(frame: RgbdFrame) -> np.ndarray:
    """World point per pixel, NaN where there is no depth return."""
    valid = frame_valid_mask(frame)
    out = np.full((*valid.shape, 3), np.nan)
    out[valid] = frame_points_world(frame)
    return out


def _local(points: np.ndarray, tag: dict[str, Any]) -> np.ndarray:
    """`points` in the tag's upright box frame."""
    q = tag.get("quat_world") or (1.0, 0.0, 0.0, 0.0)
    yaw = 2.0 * np.arctan2(float(q[3]), float(q[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    d = points - np.asarray(tag["pos_world"], dtype=np.float64)
    return np.stack([c * d[..., 0] + s * d[..., 1], c * d[..., 1] - s * d[..., 0], d[..., 2]], axis=-1)


def _object_pixels(points: np.ndarray, tag: dict[str, Any], table_z: float, sample_m: float) -> np.ndarray:
    half = np.asarray(tag["half_extents"], dtype=np.float64) + sample_m
    with np.errstate(invalid="ignore"):
        return (np.abs(_local(points, tag)) <= half).all(axis=-1) & (points[..., 2] > table_z + 2.0 * sample_m)


def _same_view(a: RgbdFrame, b: RgbdFrame) -> bool:
    return (
        a.depth_m.shape == b.depth_m.shape
        and np.allclose((a.fx, a.fy, a.cx, a.cy), (b.fx, b.fy, b.cx, b.cy))
        and np.allclose(a.cam_pos, b.cam_pos, atol=1e-3)
        and np.allclose(a.cam_rot, b.cam_rot, atol=1e-3)
    )


@dataclass(frozen=True)
class SceneRef:
    """The scene as seen just before an object is picked."""

    frame: RgbdFrame
    robot: np.ndarray  # capsules (N, 7)
    item: dict[str, Any]
    target: dict[str, Any]
    table_z: float


def _without_nudged(new: np.ndarray, before: np.ndarray, after: np.ndarray, slide_m: float, sample: float
                    ) -> np.ndarray:
    """Remove edges drawn by things that were only nudged, as a landing nudges a basket or a drawer.

    A level nudge keeps heights: such a surface was there before, as high, within the nudge's reach. A new object
    brings a height that was not. `before` and `after` are world points per pixel."""
    reach = slide_m + CHANGE_SAMPLES * sample
    r = int(np.ceil(reach / sample))
    v, u = np.nonzero(new)
    padded = np.pad(before, ((r, r), (r, r), (0, 0)), constant_values=np.inf)
    known = np.zeros(len(v), dtype=bool)
    for dv in range(2 * r + 1):
        for du in range(2 * r + 1):
            shift = np.abs(padded[v + dv, u + du] - after[v, u])
            known |= (shift[:, 2] <= sample) & (np.hypot(shift[:, 0], shift[:, 1]) <= reach)
    out = new.copy()
    out[v[known], u[known]] = False
    return out


def _own_points(
    frame: RgbdFrame, points: np.ndarray, tag: dict[str, Any], robot: np.ndarray, table_z: float
) -> np.ndarray:
    """World points on the tagged object itself. Empty if it is so thin that its removal could go unnoticed."""
    sample = pixel_footprint_m(frame, tag["pos_world"])
    if 2.0 * float(tag["half_extents"][2]) <= CHANGE_SAMPLES * sample:
        return np.empty((0, 3))
    own = points[_object_pixels(points, tag, table_z, sample)]
    return own[~capsule_mask(own, robot, ROBOT_PAD_M)]


def _enclosed(item: dict[str, Any], target: dict[str, Any], release: np.ndarray) -> bool:
    """Whether the item was let go between the target's walls: its underside below the rim, its body inside.

    Only then could it not have landed anywhere else."""
    half = np.asarray(target["half_extents"], dtype=np.float64)
    local = _local(release, target)
    margin = float(min(item["half_extents"]))
    return bool((np.abs(local[:2]) <= half[:2] - margin).all() and abs(local[2]) <= half[2])


def _hidden_at(frame: RgbdFrame, robot: np.ndarray, item: dict[str, Any], target: dict[str, Any], xy: Any) -> bool:
    """Whether the scene, not the arm, would hide an item resting in `target` below `xy`."""
    r = float(min(item["half_extents"]))
    floor = float(target["pos_world"][2]) - float(target["half_extents"][2])
    steps = np.linspace(-r, r, 5)
    gx, gy, gz = np.meshgrid(steps, steps, steps + r, indexing="ij")
    pts = np.stack([gx + float(xy[0]), gy + float(xy[1]), gz + floor], axis=-1).reshape(-1, 3)
    seen, own = _depth_at(frame, pts), _depth_of(frame, pts)
    # Outside the image nothing is seen either.
    outside = ~np.isfinite(seen)
    nearer = seen < own - pixel_footprint_m(frame, pts[0])
    cam = np.asarray(frame.cam_pos, dtype=np.float64)
    in_front = cam + (pts - cam) * (np.where(outside, own, seen) / own)[:, None]
    return bool((outside | (nearer & ~capsule_mask(in_front, robot, ROBOT_PAD_M))).mean() >= HIDDEN_MIN)


def _is_item_on(new: np.ndarray, item: dict[str, Any], target: dict[str, Any], sample: float) -> bool:
    """Whether the appeared surface can be the item resting on the target: over it, on it, and no larger."""
    half, size = np.asarray(target["half_extents"], dtype=np.float64), np.asarray(item["half_extents"])
    middle, local = _local(np.median(new, axis=0), target), _local(new, target)
    lo, hi = np.percentile(local, [2.0, 98.0], axis=0)
    longest = 2.0 * float(np.linalg.norm(size))
    stray = (np.abs(local[:, :2]) > half[:2] + max(size) + sample).any(axis=1) | (local[:, 2] < -half[2] - 2 * sample)
    return bool(
        (np.abs(middle[:2]) <= INSET * half[:2]).all()
        and stray.mean() <= STRAY_MAX
        and np.linalg.norm(hi[:2] - lo[:2]) <= longest + 2.0 * sample
        and hi[2] <= half[2] + 2.0 * float(max(size)) + sample
        and lo[2] <= half[2] + 2.0 * float(min(size)) + sample
    )


def arrival(ref: SceneRef, frame: RgbdFrame, robot: np.ndarray, release: Any) -> dict[str, Any] | None:
    """Evidence that `ref.item` is now at `ref.target`, or None if the images do not show it.

    `release` is where the item's underside was when the hand opened. `seen`: its surface appeared at the target,
    and nowhere else. Not `seen`: it left its place, appeared nowhere, was let go between the target's walls, and
    is hidden there; the caller must know that it was held until then."""
    if not _same_view(ref.frame, frame):
        return None
    item, sample = ref.item, pixel_footprint_m(ref.frame, ref.item["pos_world"])
    before, after = _points(ref.frame), _points(frame)
    source = _object_pixels(before, item, ref.table_z, sample)
    slide = _slide(_own_points(ref.frame, before, ref.target, ref.robot, ref.table_z), frame)
    if source.sum() < MIN_PIXELS or slide is None:
        return None
    target = dict(ref.target, pos_world=(np.asarray(ref.target["pos_world"]) + slide).tolist())
    delta = np.nan_to_num(frame.depth_m.astype(np.float64) - ref.frame.depth_m, posinf=0.0, neginf=0.0)
    changed = (np.abs(delta) > CHANGE_SAMPLES * sample) & np.isfinite(before).all(-1) & np.isfinite(after).all(-1)
    idx = np.flatnonzero(changed)
    is_robot = capsule_mask(before.reshape(-1, 3)[idx], ref.robot, ROBOT_PAD_M) | capsule_mask(
        after.reshape(-1, 3)[idx], robot, ROBOT_PAD_M
    )
    changed.reshape(-1)[idx[is_robot]] = False
    left = float((changed & source & (delta > 0)).sum() / source.sum())
    appeared = _without_nudged(
        changed & (delta < 0), before, after, float(np.linalg.norm(slide)), sample
    )
    new = after[appeared]
    if len(new) >= max(MIN_PIXELS, APPEARED_MIN * source.sum()):
        if left < LEFT_MIN or not _is_item_on(new, item, target, sample):
            return None
        return {"seen": True, "at": [float(v) for v in np.median(new, axis=0)]}
    at = np.asarray(release, dtype=np.float64)
    if left < LEFT_UNSEEN_MIN or not _enclosed(item, target, at) or not _hidden_at(frame, robot, item, target, at):
        return None
    return {"seen": False, "at": at.tolist()}


class Unmoved:
    """Objects whose own pixels persist since they were last segmented alone.

    A neighbour or a load can only bring depth nearer. If part of the object still reads the same and almost
    nothing receded, it is still there, whatever cluster now contains it. A light knock is measured as the
    smallest level slide that restores this agreement."""

    def __init__(self) -> None:
        self._refs: dict[str, tuple[RgbdFrame, np.ndarray, np.ndarray]] = {}

    def remember(
        self, label: str, tag: dict[str, Any], frame: RgbdFrame, robot: np.ndarray, table_z: float
    ) -> None:
        """Start from the image in which the object was labelled, before anything can touch it."""
        self._keep(label, tag, frame, _points(frame), robot, table_z)

    def _keep(self, label: str, tag: dict[str, Any], frame: RgbdFrame, points: np.ndarray, robot: np.ndarray,
              table_z: float) -> None:
        own = _own_points(frame, points, tag, robot, table_z)
        self._refs[label] = (frame, own, np.array(tag["pos_world"], dtype=np.float64))

    def update(
        self, tags: dict[str, dict[str, Any]], frame: RgbdFrame, robot: np.ndarray, table_z: float
    ) -> dict[str, list[float]]:
        """Remember the tags visible now; return the measured position of those that are not, yet persist."""
        self._refs = {k: v for k, v in self._refs.items() if k in tags}
        still: dict[str, list[float]] = {}
        points = None
        for label, tag in tags.items():
            state = tag.get("visibility", "Visible")
            if state == "Visible":
                points = _points(frame) if points is None else points
                self._keep(label, tag, frame, points, robot, table_z)
            elif state in ("Merged", "Occluded") and label in self._refs:
                then, own, pos = self._refs[label]
                slide = _slide(own, frame) if _same_view(then, frame) else None
                if slide is not None:
                    still[label] = (pos + slide).tolist()
            else:
                self._refs.pop(label, None)  # held: its last place no longer counts
        return still


def _slide(own: np.ndarray, frame: RgbdFrame) -> np.ndarray | None:
    """Level displacement (up to SLIDE_MAX_M) at which the object's points agree with the current depth."""
    if len(own) < MIN_PIXELS:
        return None
    own = own[:: max(1, len(own) // SLIDE_POINTS)]
    sample = pixel_footprint_m(frame, own.mean(axis=0))
    steps = np.arange(-SLIDE_MAX_M, SLIDE_MAX_M + 1e-9, SLIDE_STEP_M)
    slides = np.stack([*np.meshgrid(steps, steps, indexing="ij"), np.zeros((len(steps),) * 2)], -1).reshape(-1, 3)
    slides = slides[np.argsort(np.linalg.norm(slides, axis=1), kind="stable")]
    slides[0] = 0.0
    # Standing still is tried first: it needs no search and no registration error can creep in.
    for batch, same_min in ((slides[:1], SAME_MIN), (slides[1:], SLIDE_SAME_MIN)):
        error = _depth_at(frame, own + batch[:, None]) - _depth_of(frame, own + batch[:, None])
        same, receded = np.abs(error) <= CHANGE_SAMPLES * sample, error > CHANGE_SAMPLES * sample
        fits = (same.mean(axis=1) >= same_min) & (receded.mean(axis=1) <= RECEDED_MAX)
        if fits.any():
            # Clipped, so that a load on top cannot dominate the fit.
            cost = np.minimum(np.abs(error), CHANGE_SAMPLES * sample).mean(axis=1)
            return batch[np.argmin(np.where(fits, cost, np.inf))]
    return None


def _camera_points(frame: RgbdFrame, points: np.ndarray) -> np.ndarray:
    return (points - np.asarray(frame.cam_pos)) @ np.asarray(frame.cam_rot, dtype=np.float64).reshape(3, 3)


def _depth_of(frame: RgbdFrame, points: np.ndarray) -> np.ndarray:
    return _camera_points(frame, points)[..., 2] * frame.z_sign


def _depth_at(frame: RgbdFrame, points: np.ndarray) -> np.ndarray:
    """Measured depth along the ray through each point; infinite outside the image."""
    cam = _camera_points(frame, points)
    depth = np.maximum(cam[..., 2] * frame.z_sign, 1e-6)
    u = np.round(frame.cx + frame.fx * cam[..., 0] / depth).astype(int)
    v = np.round(frame.cy - frame.fy * cam[..., 1] / depth).astype(int)
    h, w = frame.depth_m.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full(depth.shape, np.inf)
    out[inside] = frame.depth_m[v[inside], u[inside]]
    return out
