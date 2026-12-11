"""MuJoCo whole-arm link capsule extraction + C11/NEON swept-volume clearance guard.

Shared across MuJoCo-backed Python adapters (e.g., LIBERO) so every robot link — including
the wide wrist housing, palm, and sliding fingers — is checked against live depth obstacles
using Fulcrum's native ARM64 NEON SIMD kernel (`libfulcrum_memory.dylib`).
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile


def _aabb_to_world_capsule(
    center_local: np.ndarray,
    half_local: np.ndarray,
    geom_xpos: np.ndarray,
    geom_xmat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    max_axis = int(np.argmax(half_local))
    r = max(float(half_local[a]) for a in range(3) if a != max_axis)
    r = max(r, 0.004)
    half_seg = max(0.0, float(half_local[max_axis]) - r)
    lp0 = center_local.copy()
    lp1 = center_local.copy()
    lp0[max_axis] -= half_seg
    lp1[max_axis] += half_seg
    p0 = geom_xpos + geom_xmat @ lp0
    p1 = geom_xpos + geom_xmat @ lp1
    return p0, p1, r


def extract_mujoco_arm_capsules(sim: Any, grip_site_id: int) -> tuple[np.ndarray, list[str], list[bool]]:
    """Extract live world-frame collision capsules `(N, 7)` directly from `sim.model` / `sim.data`.

    Walks from `grip_site_id` up to worldbody plus all child gripper bodies (palm + fingers),
    computing exact capsules for primitives and mesh AABBs with zero hardcoded link dimensions.
    Returns `(caps_f32[N,7], link_names, is_hand_mask)`.
    """
    m = sim.model
    d = sim.data
    ee_body = int(m.site_bodyid[grip_site_id])

    chain: list[int] = []
    cur = ee_body
    while cur > 0:
        chain.append(cur)
        cur = int(m.body_parentid[cur])
    chain.reverse()
    hand_bodies = {ee_body}
    geom_chain = [b for b in chain if int(m.body_geomnum[b]) > 0]
    # Include the last 4 geom-bearing arm/wrist bodies (forearm, link5, link6, link7, hand)
    # regardless of zero-geom wrapper frames (`right_hand`, `eef`), plus all finger descendants.
    parent_set = set(geom_chain[-5:]) if len(geom_chain) >= 5 else set(geom_chain)
    changed = True
    while changed:
        changed = False
        for bid in range(1, m.nbody):
            if bid not in hand_bodies and int(m.body_parentid[bid]) in hand_bodies:
                hand_bodies.add(bid)
                changed = True

    all_bodies = list(chain) + [b for b in sorted(hand_bodies) if b not in chain]
    caps: list[list[float]] = []
    names: list[str] = []
    is_hand: list[bool] = []

    g_plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    g_cap = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    g_cyl = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    g_sph = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    g_box = int(mujoco.mjtGeom.mjGEOM_BOX)
    g_mesh = int(mujoco.mjtGeom.mjGEOM_MESH)

    for bid in all_bodies:
        gstart = int(m.body_geomadr[bid])
        gnum = int(m.body_geomnum[bid])
        if gstart < 0 or gnum <= 0:
            continue
        bname = m.body_id2name(bid) or f"body_{bid}"
        has_col = any(
            int(m.geom_type[g]) != g_plane
            and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
            for g in range(gstart, gstart + gnum)
        )
        for g in range(gstart, gstart + gnum):
            gt = int(m.geom_type[g])
            if gt == g_plane:
                continue
            if has_col and int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
                continue
            gxpos = np.asarray(d.geom_xpos[g], dtype=np.float64)
            gxmat = np.asarray(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
            gsize = np.asarray(m.geom_size[g], dtype=np.float64)
            gname = m.geom_id2name(g) or bname

            if gt in (g_cap, g_cyl):
                r, h = float(gsize[0]), float(gsize[1])
                axis_w = gxmat[:, 2] * h
                p0, p1 = gxpos - axis_w, gxpos + axis_w
            elif gt == g_sph:
                p0, p1, r = gxpos, gxpos, float(gsize[0])
            elif gt == g_box:
                p0, p1, r = _aabb_to_world_capsule(np.zeros(3), gsize, gxpos, gxmat)
            elif gt == g_mesh:
                mid = int(m.geom_dataid[g])
                if mid < 0 or mid >= m.nmesh:
                    continue
                vadr = int(m.mesh_vertadr[mid])
                vnum = int(m.mesh_vertnum[mid])
                if vnum <= 0:
                    continue
                verts = np.asarray(m.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
                bmin = verts.min(axis=0)
                bmax = verts.max(axis=0)
                p0, p1, r = _aabb_to_world_capsule(0.5 * (bmin + bmax), 0.5 * (bmax - bmin), gxpos, gxmat)
            else:
                continue

            caps.append([float(p0[0]), float(p0[1]), float(p0[2]), float(p1[0]), float(p1[1]), float(p1[2]), float(r)])
            names.append(str(gname))
            is_hand.append(bid in hand_bodies or bid in parent_set)

    if not caps:
        raise RuntimeError("No robot collision capsules discovered from MuJoCo model")
    return np.asarray(caps, dtype=np.float32), names, is_hand


def check_swept_wrist_clearance(
    rgbd: NativeRgbdPerception,
    frame: RgbdFrame,
    profile: RobotProfile,
    *,
    table_z: float,
    sim: Any,
    grip_site_id: int,
    ee_start: np.ndarray,
    ee_end: np.ndarray,
    exclude_aabbs: list[list[float]] | None = None,
    n_samples: int = 5,
) -> tuple[float, str]:
    """Swept-volume C11/NEON collision dry-run for the wrist, palm, and fingers along `ee_start -> ee_end`.

    Masks the robot's current body from `frame.depth_m`, sweeps all hand/wrist capsules across
    `n_samples` waypoints along the transit segment, and returns `(min_clearance_m, worst_link_name)`.
    """
    cur_caps, names, is_hand = extract_mujoco_arm_capsules(sim, grip_site_id)
    hand_idx = [i for i, flag in enumerate(is_hand) if flag]
    if not hand_idx:
        hand_idx = list(range(len(names)))

    delta = np.asarray(ee_end, dtype=np.float64) - np.asarray(ee_start, dtype=np.float64)
    swept: list[np.ndarray] = []
    swept_names: list[str] = []
    steps = max(2, int(n_samples))
    for k in range(1, steps + 1):
        alpha = k / float(steps)
        shift = (delta * alpha).astype(np.float32)
        for idx in hand_idx:
            c = cur_caps[idx].copy()
            c[0:3] += shift
            c[3:6] += shift
            swept.append(c)
            swept_names.append(names[idx])

    query_arr = np.asarray(swept, dtype=np.float32)
    excl_arr = np.asarray(exclude_aabbs, dtype=np.float32) if exclude_aabbs else None
    min_d, worst = rgbd.check_capsules_clearance(
        frame,
        profile,
        table_z=table_z,
        cur_arm_caps=cur_caps,
        query_caps=query_arr,
        exclude_aabbs=excl_arr,
        stride_px=2,
        robot_pad_m=0.020,
    )
    worst_name = swept_names[worst] if 0 <= worst < len(swept_names) else "none"
    return min_d, worst_name


def compute_visual_sig_py(
    centroid: list[float],
    half_extents: list[float],
    mean_rgb: list[float] | None = None,
    rgb_std: float | None = None,
) -> np.ndarray:
    """Exact Python mirror of Rust 3D topple-invariant `compute_visual_signature_with_contrast`."""
    _ = centroid
    d0, d1, d2 = sorted((max(float(v), 1e-4) for v in half_extents[:3]), reverse=True)
    vol = max(8.0 * d0 * d1 * d2, 1e-7)
    elong = min(d0 / d2, 10.0)
    if mean_rgb is not None and len(mean_rgb) >= 3:
        r, g, b = (min(max(float(v), 0.0), 1.0) for v in mean_rgb[:3])
        tail = 0.16 * min(max(float(rgb_std), 0.0), 1.0) if rgb_std is not None else 0.025 * elong
        return np.array(
            [d0, d1, d2, 0.02 * math.log(vol), tail, 0.14 * r, 0.14 * g, 0.14 * b],
            dtype=np.float32,
        )
    return np.array(
        [
            d0,
            d1,
            d2,
            0.02 * math.log(vol),
            0.02 * elong,
            0.02 * min(d0 / d1, 10.0),
            0.02 * min(d1 / d2, 10.0),
            0.30 * (d0 + d1 + d2),
        ],
        dtype=np.float32,
    )
