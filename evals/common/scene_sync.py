"""Shared MuJoCo state synchronizer driven by Fulcrum's POSIX shared-memory snapshots.

Used by both `evals/live_viewer.py` (60 FPS interactive 3D window) and
`evals/common/camera_sensor.py` (offscreen RGB camera rendering with Set-of-Mark overlays).
Works identically whether objects are semantically tagged or 100% unlabeled clusters,
reconstructs multi-geom body origins accurately (`bpos = centroid - R(q) * lc`),
and syncs articulated sliding joints (e.g. drawers) from their live handle cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np


def _quat_to_rotmat(q: list[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n > 1e-9:
        w, x, y, z = w / n, x / n, y / n, z / n
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _body_local_aabb(model: mujoco.MjModel, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact body-local bounding-box center and half-extents across all geoms on `body_id`."""
    gstart = int(model.body_geomadr[body_id])
    gnum = int(model.body_geomnum[body_id])
    if gstart < 0 or gnum <= 0:
        return np.zeros(3, dtype=np.float64), np.full(3, 0.02, dtype=np.float64)

    bmin = np.full(3, 1e9, dtype=np.float64)
    bmax = np.full(3, -1e9, dtype=np.float64)
    for g in range(gstart, gstart + gnum):
        gp = model.geom_pos[g]
        gs = model.geom_size[g]
        gtype = int(model.geom_type[g])
        if gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            extra = float(gs[0]) if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0
            he = np.array([float(gs[0]), float(gs[0]), float(gs[1]) + extra], dtype=np.float64)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            he = np.array([float(gs[0]), float(gs[0]), float(gs[0])], dtype=np.float64)
        else:
            he = np.array([float(gs[0]), float(gs[1]), float(gs[2])], dtype=np.float64)
        bmin = np.minimum(bmin, gp - he)
        bmax = np.maximum(bmax, gp + he)

    return 0.5 * (bmin + bmax), 0.5 * (bmax - bmin)


@dataclass
class _FreeObjHandle:
    label: str
    qpos_adr: int
    local_center: np.ndarray
    sorted_extents: np.ndarray
    last_centroid: np.ndarray


@dataclass
class _SlideObjHandle:
    label: str
    qpos_adr: int
    slide_min: float
    slide_max: float
    world_axis: np.ndarray
    rest_centroid: np.ndarray
    sorted_extents: np.ndarray


@dataclass
class SceneSyncHandles:
    arm_qpos: list[int] = field(default_factory=list)
    finger_qpos: list[int] = field(default_factory=list)
    free_objs: list[_FreeObjHandle] = field(default_factory=list)
    slide_objs: list[_SlideObjHandle] = field(default_factory=list)
    static_obj_centroids: list[np.ndarray] = field(default_factory=list)

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> "SceneSyncHandles":
        handles = cls()
        rest_data = mujoco.MjData(model)
        mujoco.mj_forward(model, rest_data)

        # Map each body to its ancestor chain so slide joints can find child `obj_*` handles.
        obj_bodies: list[tuple[int, str]] = []
        for b in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname.startswith("obj_"):
                obj_bodies.append((b, bname[len("obj_") :]))

        for j in range(model.njnt):
            jtype = int(model.jnt_type[j])
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            adr = int(model.jnt_qposadr[j])
            bid = int(model.jnt_bodyid[j])

            if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                handles.arm_qpos.append(adr)
            elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) and "finger" in jname:
                handles.finger_qpos.append(adr)
            elif jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if not bname.startswith("obj_"):
                    continue
                lc, he = _body_local_aabb(model, bid)
                rmat = rest_data.xmat[bid].reshape(3, 3)
                rest_centroid = rest_data.xpos[bid] + rmat @ lc
                handles.free_objs.append(
                    _FreeObjHandle(
                        label=bname[len("obj_") :],
                        qpos_adr=adr,
                        local_center=lc,
                        sorted_extents=np.sort(he),
                        last_centroid=rest_centroid.copy(),
                    )
                )
            elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                # Find any child `obj_*` body attached under this articulated slide body.
                child_obj: tuple[int, str] | None = None
                for ob, olabel in obj_bodies:
                    cur = ob
                    while cur > 0:
                        if cur == bid:
                            child_obj = (ob, olabel)
                            break
                        cur = int(model.body_parentid[cur])
                    if child_obj is not None:
                        break
                if child_obj is None:
                    continue
                ob, olabel = child_obj
                lc, he = _body_local_aabb(model, ob)
                rmat_child = rest_data.xmat[ob].reshape(3, 3)
                rest_centroid = rest_data.xpos[ob] + rmat_child @ lc
                rmat_jnt = rest_data.xmat[bid].reshape(3, 3)
                world_axis = rmat_jnt @ model.jnt_axis[j]
                anorm = float(np.linalg.norm(world_axis))
                if anorm > 1e-9:
                    world_axis = world_axis / anorm
                smin, smax = float(model.jnt_range[j][0]), float(model.jnt_range[j][1])
                if smax <= smin:
                    smin, smax = -0.35, 0.35
                handles.slide_objs.append(
                    _SlideObjHandle(
                        label=olabel,
                        qpos_adr=adr,
                        slide_min=smin,
                        slide_max=smax,
                        world_axis=world_axis,
                        rest_centroid=rest_centroid,
                        sorted_extents=np.sort(he),
                    )
                )

        # Record static `obj_*` bodies (e.g. fixed catching bowls) so free objects never steal their cluster.
        dynamic_labels = {o.label for o in handles.free_objs} | {s.label for s in handles.slide_objs}
        for ob, olabel in obj_bodies:
            if olabel in dynamic_labels:
                continue
            lc, _ = _body_local_aabb(model, ob)
            rmat = rest_data.xmat[ob].reshape(3, 3)
            handles.static_obj_centroids.append(rest_data.xpos[ob] + rmat @ lc)

        return handles

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, world: dict[str, Any]) -> None:
        telem = world["telemetry"]
        q = telem.get("q", [])
        for i, adr in enumerate(self.arm_qpos):
            if i < len(q):
                data.qpos[adr] = q[i]

        half_w = max(0.0, min(0.04, 0.5 * float(telem.get("jaw_width_m", 0.0))))
        for adr in self.finger_qpos:
            data.qpos[adr] = half_w

        # Build live pose candidates from tagged objects (by label) AND unlabeled clusters.
        tagged_by_label = {o["label"]: o for o in world.get("objects", [])}
        clusters = world.get("clusters", [])
        used_clusters: set[int] = set()

        # 0. Reserve clusters belonging to static `obj_*` bodies first so occluded free objects
        #    never snap onto a fixed bowl or cabinet.
        for sc in self.static_obj_centroids:
            for idx, cl in enumerate(clusters):
                if idx not in used_clusters and float(np.linalg.norm(np.asarray(cl["centroid"]) - sc)) < 0.045:
                    used_clusters.add(idx)
                    break

        # 1. Sync articulated sliding objects (e.g. drawer_slide via obj_drawer_handle).
        for sl in self.slide_objs:
            centroid = None
            if sl.label in tagged_by_label:
                centroid = np.asarray(tagged_by_label[sl.label]["pos_world"], dtype=np.float64)
            else:
                best_idx = -1
                best_cost = 0.08
                for idx, cl in enumerate(clusters):
                    if idx in used_clusters:
                        continue
                    c = np.asarray(cl["centroid"], dtype=np.float64)
                    proj = float(np.clip(np.dot(c - sl.rest_centroid, sl.world_axis), sl.slide_min, sl.slide_max))
                    perp = float(np.linalg.norm((c - sl.rest_centroid) - proj * sl.world_axis))
                    ext_err = float(np.linalg.norm(np.sort(np.asarray(cl["half_extents"])) - sl.sorted_extents))
                    if perp > 0.045 or ext_err > 0.035:
                        continue
                    cost = perp + 2.5 * ext_err
                    if cost < best_cost:
                        best_cost = cost
                        best_idx = idx
                if best_idx >= 0:
                    used_clusters.add(best_idx)
                    centroid = np.asarray(clusters[best_idx]["centroid"], dtype=np.float64)

            if centroid is not None:
                s = float(np.clip(np.dot(centroid - sl.rest_centroid, sl.world_axis), sl.slide_min, sl.slide_max))
                data.qpos[sl.qpos_adr] = s

        # 2. Sync free rigid objects (tagged label match first, then shape+proximity cluster match).
        unmatched_free: list[_FreeObjHandle] = []
        for obj in self.free_objs:
            if obj.label in tagged_by_label:
                rec = tagged_by_label[obj.label]
                c = np.asarray(rec["pos_world"], dtype=np.float64)
                quat = rec.get("quat_world", [1.0, 0.0, 0.0, 0.0])
                self._write_free(data, obj, c, quat)
                # Mark corresponding cluster used so untagged objects don't double-claim it.
                for idx, cl in enumerate(clusters):
                    if idx not in used_clusters and float(np.linalg.norm(np.asarray(cl["centroid"]) - c)) < 0.03:
                        used_clusters.add(idx)
                        break
            else:
                unmatched_free.append(obj)

        for obj in unmatched_free:
            best_idx = -1
            best_cost = 0.55
            for idx, cl in enumerate(clusters):
                if idx in used_clusters:
                    continue
                c = np.asarray(cl["centroid"], dtype=np.float64)
                dist = float(np.linalg.norm(c - obj.last_centroid))
                ext_err = float(np.linalg.norm(np.sort(np.asarray(cl["half_extents"])) - obj.sorted_extents))
                if ext_err > 0.035:
                    continue
                cost = dist + 4.0 * ext_err
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx
            if best_idx >= 0:
                used_clusters.add(best_idx)
                cl = clusters[best_idx]
                c = np.asarray(cl["centroid"], dtype=np.float64)
                quat = cl.get("quat_world", [1.0, 0.0, 0.0, 0.0])
                self._write_free(data, obj, c, quat)

        mujoco.mj_forward(model, data)

    @staticmethod
    def _write_free(
        data: mujoco.MjData,
        obj: _FreeObjHandle,
        centroid: np.ndarray,
        quat: list[float],
    ) -> None:
        rmat = _quat_to_rotmat(quat)
        bpos = centroid - rmat @ obj.local_center
        data.qpos[obj.qpos_adr : obj.qpos_adr + 3] = bpos
        data.qpos[obj.qpos_adr + 3 : obj.qpos_adr + 7] = quat
        obj.last_centroid = centroid.copy()
