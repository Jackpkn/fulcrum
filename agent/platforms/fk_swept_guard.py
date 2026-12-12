"""Forward-Kinematics (`mj_kinematics`) `SO(3)` Whole-Wrist & Payload Swept-Volume Guard.

Evaluates 6-8 interpolated `(position, SO(3) SLERP)` waypoints along proposed transits, rounded
via-point blend arcs, and tilted descents on a scratch `mujoco.MjData` via damped-least-squares
Jacobian IK + `mj_kinematics` (never approximating rotational arcs by linear endpoint translation).

Sweeps `link5..link7`, the wide wrist/palm housing, sliding fingers, AND any carried 3D payload
against live RGB-D depth via Fulcrum's ARM64 NEON SIMD kernel, returning structured actionable
refusals (`REFUSED: <link> collides with <obstacle_id> at z=<z>m`).
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from agent.platforms.arm_collision import _aabb_to_world_capsule, extract_mujoco_arm_capsules
from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile
from agent.platforms.rgbd_geometry import _axis_angle_mat, so3_rot_error


def slerp_rot(r_start: np.ndarray, r_end: np.ndarray, alpha: float) -> np.ndarray:
    """Exact geodesic `SO(3)` rotation interpolation `R(alpha)` for `alpha in [0, 1]`."""
    t = float(np.clip(alpha, 0.0, 1.0))
    if t <= 1e-6:
        return r_start.copy()
    if t >= 1.0 - 1e-6:
        return r_end.copy()
    omega = so3_rot_error(r_end, r_start)
    ang = float(np.linalg.norm(omega))
    if ang < 1e-6:
        return r_start.copy()
    return _axis_angle_mat(omega / ang, t * ang) @ r_start


def build_held_payload_local_capsules(
    ee_pos: np.ndarray,
    ee_rot: np.ndarray,
    payload_center_world: np.ndarray,
    payload_half_extents: list[float],
    rim_offset_xy: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Represent a carried object (including a drooping rim-pinched 26 cm plate) as 3 EE-local capsules."""
    hx, hy, hz = (float(v) for v in payload_half_extents[:3])
    r_horiz = max(hx, hy)
    r_cap = max(0.016, min(hz * 1.25, 0.032))
    p_ctr = np.asarray(payload_center_world, dtype=np.float64)

    # If held by a single rim edge (`rim_offset_xy` points from center -> pinched rim),
    # model the physical gravity droop from the pinched near rim down to the far rim!
    roff = np.asarray(rim_offset_xy, dtype=np.float64).reshape(-1)[:2] if rim_offset_xy is not None else np.zeros(2)
    rn = float(np.linalg.norm(roff))
    if rn > 0.025:
        u_in = np.array([-roff[0] / rn, -roff[1] / rn], dtype=np.float64)
        u_lat = np.array([-u_in[1], u_in[0]], dtype=np.float64)
        droop_slope = 0.46  # ~25 deg net plate-plane droop below horizontal under rim clamp
    else:
        u_in = np.array([1.0, 0.0], dtype=np.float64)
        u_lat = np.array([0.0, 1.0], dtype=np.float64)
        droop_slope = 0.0

    span = max(0.02, r_horiz - 0.5 * r_cap)
    out: list[tuple[np.ndarray, np.ndarray, float]] = []
    for radial_frac in (-0.58, 0.0, 0.58):
        rad_off = radial_frac * span
        half_chord = math.sqrt(max(0.0001, span * span - rad_off * rad_off))
        dz = -droop_slope * rad_off
        mid_w = p_ctr + np.array([u_in[0] * rad_off, u_in[1] * rad_off, dz], dtype=np.float64)
        lat_w = np.array([u_lat[0] * half_chord, u_lat[1] * half_chord, 0.0], dtype=np.float64)
        lp0 = ee_rot.T @ ((mid_w - lat_w) - ee_pos)
        lp1 = ee_rot.T @ ((mid_w + lat_w) - ee_pos)
        out.append((lp0, lp1, r_cap))
    return out


class FkSweptClearanceGuard:
    """Scratch-`MjData` `SO(3)` FK swept-volume collision checker with obstacle attribution."""

    def __init__(self, sim: Any, grip_site_id: int) -> None:
        self._sim = sim
        self._m = getattr(sim.model, "_model", sim.model)
        self._grip_site_id = int(grip_site_id)
        self._scratch = mujoco.MjData(self._m)
        self._jacp = np.zeros((3, int(self._m.nv)), dtype=np.float64)
        self._jacr = np.zeros((3, int(self._m.nv)), dtype=np.float64)

        ee_body = int(self._m.site_bodyid[self._grip_site_id])
        chain: list[int] = []
        cur = ee_body
        while cur > 0:
            chain.append(cur)
            cur = int(self._m.body_parentid[cur])
        chain.reverse()

        # Discover arm hinge/slide joint qpos & dof addresses dynamically from `mjModel`.
        chain_set = set(chain)
        q_adrs: list[int] = []
        d_adrs: list[int] = []
        q_lo: list[float] = []
        q_hi: list[float] = []
        j_hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        j_slide = int(mujoco.mjtJoint.mjJNT_SLIDE)
        for jid in range(int(self._m.njnt)):
            bid = int(self._m.jnt_bodyid[jid])
            jtype = int(self._m.jnt_type[jid])
            if bid in chain_set and jtype in (j_hinge, j_slide):
                q_adrs.append(int(self._m.jnt_qposadr[jid]))
                d_adrs.append(int(self._m.jnt_dofadr[jid]))
                if int(self._m.jnt_limited[jid]):
                    q_lo.append(float(self._m.jnt_range[jid, 0]))
                    q_hi.append(float(self._m.jnt_range[jid, 1]))
                else:
                    q_lo.append(-1e4)
                    q_hi.append(1e4)
        if not q_adrs:
            raise RuntimeError("FkSweptClearanceGuard found zero articulated arm joints")
        self._q_adrs = np.asarray(q_adrs, dtype=np.int32)
        self._d_adrs = np.asarray(d_adrs, dtype=np.int32)
        self._q_lo = np.asarray(q_lo, dtype=np.float64)
        self._q_hi = np.asarray(q_hi, dtype=np.float64)

        # Pre-index the last 5 geom-bearing bodies (forearm/elbow link4, link5, link6, link7, hand)
        # regardless of zero-geom wrapper frames, plus all finger descendants.
        geom_chain = [b for b in chain if int(self._m.body_geomnum[b]) > 0]
        swept_bodies = set(geom_chain[-5:]) if len(geom_chain) >= 5 else set(geom_chain)
        swept_bodies.update(chain[-4:])
        changed = True
        while changed:
            changed = False
            for bid in range(1, int(self._m.nbody)):
                if bid not in swept_bodies and int(self._m.body_parentid[bid]) in swept_bodies:
                    swept_bodies.add(bid)
                    changed = True

        g_plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
        self._swept_geoms: list[tuple[int, str, int, np.ndarray, np.ndarray]] = []
        for bid in sorted(swept_bodies):
            gstart = int(self._m.body_geomadr[bid])
            gnum = int(self._m.body_geomnum[bid])
            if gstart < 0 or gnum <= 0:
                continue
            bname = str(sim.model.body_id2name(bid) or f"body_{bid}")
            has_col = any(
                int(self._m.geom_type[g]) != g_plane
                and (int(self._m.geom_contype[g]) != 0 or int(self._m.geom_conaffinity[g]) != 0)
                for g in range(gstart, gstart + gnum)
            )
            for g in range(gstart, gstart + gnum):
                gt = int(self._m.geom_type[g])
                if gt == g_plane:
                    continue
                if has_col and int(self._m.geom_contype[g]) == 0 and int(self._m.geom_conaffinity[g]) == 0:
                    continue
                gname = str(sim.model.geom_id2name(g) or bname)
                bmin = np.zeros(3, dtype=np.float64)
                bmax = np.zeros(3, dtype=np.float64)
                if gt == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid = int(self._m.geom_dataid[g])
                    if 0 <= mid < int(self._m.nmesh):
                        vadr = int(self._m.mesh_vertadr[mid])
                        vnum = int(self._m.mesh_vertnum[mid])
                        if vnum > 0:
                            verts = np.asarray(self._m.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
                            bmin = verts.min(axis=0)
                            bmax = verts.max(axis=0)
                self._swept_geoms.append((g, gname, gt, 0.5 * (bmin + bmax), 0.5 * (bmax - bmin)))

    def _extract_scratch_capsules(
        self,
        payload_local: list[tuple[np.ndarray, np.ndarray, float]] | None,
    ) -> tuple[list[list[float]], list[str]]:
        g_cap = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        g_cyl = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        g_sph = int(mujoco.mjtGeom.mjGEOM_SPHERE)
        g_box = int(mujoco.mjtGeom.mjGEOM_BOX)
        g_mesh = int(mujoco.mjtGeom.mjGEOM_MESH)

        caps: list[list[float]] = []
        names: list[str] = []
        for g, gname, gt, mesh_c, mesh_he in self._swept_geoms:
            gxpos = np.asarray(self._scratch.geom_xpos[g], dtype=np.float64)
            gxmat = np.asarray(self._scratch.geom_xmat[g], dtype=np.float64).reshape(3, 3)
            gsize = np.asarray(self._m.geom_size[g], dtype=np.float64)
            if gt in (g_cap, g_cyl):
                r, h = float(gsize[0]), float(gsize[1])
                ax = gxmat[:, 2] * h
                p0, p1 = gxpos - ax, gxpos + ax
            elif gt == g_sph:
                p0, p1, r = gxpos, gxpos, float(gsize[0])
            elif gt == g_box:
                p0, p1, r = _aabb_to_world_capsule(np.zeros(3), gsize, gxpos, gxmat)
            elif gt == g_mesh:
                p0, p1, r = _aabb_to_world_capsule(mesh_c, mesh_he, gxpos, gxmat)
            else:
                continue
            caps.append([float(p0[0]), float(p0[1]), float(p0[2]), float(p1[0]), float(p1[1]), float(p1[2]), float(r)])
            names.append(gname)

        if payload_local:
            s_pos = np.asarray(self._scratch.site_xpos[self._grip_site_id], dtype=np.float64)
            s_rot = np.asarray(self._scratch.site_xmat[self._grip_site_id], dtype=np.float64).reshape(3, 3)
            for lp0, lp1, lr in payload_local:
                wp0 = s_pos + s_rot @ lp0
                wp1 = s_pos + s_rot @ lp1
                caps.append([float(wp0[0]), float(wp0[1]), float(wp0[2]), float(wp1[0]), float(wp1[1]), float(wp1[2]), float(lr)])
                names.append("held_payload")
        return caps, names

    def _solve_fk_at_pose(self, target_pos: np.ndarray, target_rot: np.ndarray, max_iters: int = 10) -> None:
        damping_sq = 0.045 * 0.045
        eye6 = np.eye(6, dtype=np.float64) * damping_sq
        for _ in range(max_iters):
            mujoco.mj_kinematics(self._m, self._scratch)
            mujoco.mj_comPos(self._m, self._scratch)
            cur_p = np.asarray(self._scratch.site_xpos[self._grip_site_id], dtype=np.float64)
            cur_r = np.asarray(self._scratch.site_xmat[self._grip_site_id], dtype=np.float64).reshape(3, 3)
            ep = target_pos - cur_p
            er = so3_rot_error(target_rot, cur_r)
            if float(np.linalg.norm(ep)) < 0.002 and float(np.linalg.norm(er)) < 0.03:
                return
            mujoco.mj_jacSite(self._m, self._scratch, self._jacp, self._jacr, self._grip_site_id)
            j_sub = np.vstack([self._jacp[:, self._d_adrs], self._jacr[:, self._d_adrs]])
            rhs = np.concatenate([ep, er])
            dq = j_sub.T @ np.linalg.solve(j_sub @ j_sub.T + eye6, rhs)
            q_cur = self._scratch.qpos[self._q_adrs]
            self._scratch.qpos[self._q_adrs] = np.clip(q_cur + dq, self._q_lo, self._q_hi)
        mujoco.mj_kinematics(self._m, self._scratch)

    def capsules_at_pose(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Robot link capsules `(N, 7)` after IK to the EE pose `(pos, rot)`, seeded from the live joints."""
        raw_d = getattr(self._sim.data, "_data", self._sim.data)
        self._scratch.qpos[:] = raw_d.qpos[:]
        self._solve_fk_at_pose(np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64), max_iters=25)
        caps, names = self._extract_scratch_capsules(None)
        return np.asarray(caps, dtype=np.float64).reshape(-1, 7), names

    def check_so3_trajectory(
        self,
        rgbd: NativeRgbdPerception,
        frame: RgbdFrame,
        profile: RobotProfile,
        *,
        table_z: float,
        waypoints_pos: list[np.ndarray],
        rot_start: np.ndarray,
        rot_end: np.ndarray,
        tags: dict[str, dict[str, Any]],
        clusters: list[dict[str, Any]],
        waypoints_rot: list[np.ndarray] | None = None,
        exclude_labels: list[str] | None = None,
        payload_local: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
        current_payload_mask: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
        n_samples: int = 7,
        min_clearance_m: float = 0.010,
    ) -> dict[str, Any]:
        """Evaluate `mj_kinematics` `SO(3)` waypoints (including exact corners) and attribute collisions."""
        raw_d = getattr(self._sim.data, "_data", self._sim.data)
        self._scratch.qpos[:] = raw_d.qpos[:]
        mujoco.mj_kinematics(self._m, self._scratch)

        # Capture current robot + currently held payload capsules BEFORE perturbing `_scratch`
        # so the held object's own current depth pixels in `frame` are masked out cleanly.
        cur_caps_arr, _, _ = extract_mujoco_arm_capsules(self._sim, self._grip_site_id)
        held_midair_aabb: list[float] | None = None
        mask_payload = current_payload_mask if current_payload_mask is not None else payload_local
        if mask_payload:
            init_caps_list, _ = self._extract_scratch_capsules(mask_payload)
            payload_only = np.asarray(
                [c for c in init_caps_list[-len(mask_payload) :]], dtype=np.float32
            ).reshape(-1, 7)
            p_pts = np.vstack([payload_only[:, 0:3], payload_only[:, 3:6]])
            r_max = float(np.max(payload_only[:, 6]))
            p_min = p_pts.min(axis=0) - (r_max + 0.036)
            p_max = p_pts.max(axis=0) + (r_max + 0.036)
            # Mask the held payload's own current mid-air silhouette (including a tilted plate's
            # drooping far rim down to `table_z + 4.8 cm`) right at its current XY footprint.
            z_lo = max(float(table_z) + 0.048, float(p_min[2]) - 0.025)
            z_hi = max(z_lo + 0.020, float(p_max[2]) + 0.020)
            if float(p_max[2]) > float(table_z) + 0.075:
                held_midair_aabb = [
                    0.5 * float(p_min[0] + p_max[0]),
                    0.5 * float(p_min[1] + p_max[1]),
                    0.5 * (z_lo + z_hi),
                    0.5 * float(p_max[0] - p_min[0]),
                    0.5 * float(p_max[1] - p_min[1]),
                    0.5 * (z_hi - z_lo),
                ]
            payload_only[:, 6] += 0.036
            cur_caps = np.vstack([cur_caps_arr, payload_only])
        else:
            cur_caps = cur_caps_arr

        pts = [np.asarray(p, dtype=np.float64) for p in waypoints_pos]
        if len(pts) < 2:
            cur_p = np.asarray(self._scratch.site_xpos[self._grip_site_id], dtype=np.float64)
            pts = [cur_p] + pts

        all_caps: list[list[float]] = []
        all_names: list[str] = []
        if waypoints_rot is not None and len(waypoints_rot) == len(pts):
            sub_per_seg = max(3, int(math.ceil(n_samples / max(1, len(pts) - 1))))
            for seg_i in range(len(pts) - 1):
                p_a, p_b = pts[seg_i], pts[seg_i + 1]
                r_a, r_b = waypoints_rot[seg_i], waypoints_rot[seg_i + 1]
                for sub_k in range(1, sub_per_seg + 1):
                    t_local = sub_k / float(sub_per_seg)
                    p_k = p_a + t_local * (p_b - p_a)
                    r_k = slerp_rot(r_a, r_b, t_local)
                    self._solve_fk_at_pose(p_k, r_k)
                    c_k, n_k = self._extract_scratch_capsules(payload_local)
                    all_caps.extend(c_k)
                    all_names.extend(n_k)
        else:
            seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
            total_len = sum(seg_lens)
            steps = max(4, int(n_samples))
            for k in range(1, steps + 1):
                alpha = k / float(steps)
                if total_len < 1e-6:
                    p_k = pts[-1]
                else:
                    target_s = alpha * total_len
                    acc = 0.0
                    p_k = pts[-1]
                    for idx, sl in enumerate(seg_lens):
                        if acc + sl >= target_s or idx == len(seg_lens) - 1:
                            local_t = (target_s - acc) / max(sl, 1e-6)
                            p_k = pts[idx] + np.clip(local_t, 0.0, 1.0) * (pts[idx + 1] - pts[idx])
                            break
                        acc += sl
                r_k = slerp_rot(rot_start, rot_end, alpha)
                self._solve_fk_at_pose(p_k, r_k)
                c_k, n_k = self._extract_scratch_capsules(payload_local)
                all_caps.extend(c_k)
                all_names.extend(n_k)
        excl: list[list[float]] = []
        if held_midair_aabb is not None:
            excl.append(held_midair_aabb)
        excl_set = set(exclude_labels or [])
        for lbl in excl_set:
            meta = tags.get(lbl)
            if meta is not None:
                c = meta["pos_world"]
                he = meta["half_extents"]
                qw, _, _, qz = [float(v) for v in meta.get("quat_world", [1.0, 0.0, 0.0, 0.0])]
                yaw = 2.0 * math.atan2(qz, qw)
                cy, sy = abs(math.cos(yaw)), abs(math.sin(yaw))
                whx = cy * float(he[0]) + sy * float(he[1]) + 0.026
                why = sy * float(he[0]) + cy * float(he[1]) + 0.026
                excl.append(
                    [
                        float(c[0]),
                        float(c[1]),
                        float(c[2]),
                        whx,
                        why,
                        float(he[2]) + 0.024,
                    ]
                )

        query_arr = np.asarray(all_caps, dtype=np.float32)
        excl_arr = np.asarray(excl, dtype=np.float32) if excl else None
        min_d, worst_idx = rgbd.check_capsules_clearance(
            frame,
            profile,
            table_z=table_z,
            cur_arm_caps=cur_caps,
            query_caps=query_arr,
            exclude_aabbs=excl_arr,
            stride_px=2,
            robot_pad_m=0.020,
        )
        worst_link = all_names[worst_idx] if 0 <= worst_idx < len(all_names) else "none"
        if min_d >= min_clearance_m:
            return {
                "ok": True,
                "clearance_m": round(float(min_d), 4),
                "colliding_link": worst_link,
                "obstacle_id": None,
            }

        cap = query_arr[worst_idx] if 0 <= worst_idx < len(query_arr) else np.zeros(7, dtype=np.float32)
        mid_xyz = 0.5 * (cap[0:3].astype(np.float64) + cap[3:6].astype(np.float64))
        obs_id, obs_z = _attribute_obstacle(mid_xyz, tags, clusters, excl_set, table_z)
        return {
            "ok": False,
            "clearance_m": round(float(min_d), 4),
            "colliding_link": worst_link,
            "obstacle_id": obs_id,
            "collision_xyz": [round(float(v), 4) for v in mid_xyz],
            "collision_z_m": round(obs_z, 3),
            "message": f"REFUSED: {worst_link} collides with {obs_id} at z={obs_z:.2f}m",
        }


def _attribute_obstacle(
    query_xyz: np.ndarray,
    tags: dict[str, dict[str, Any]],
    clusters: list[dict[str, Any]],
    excl_set: set[str],
    table_z: float,
) -> tuple[str, float]:
    best_id = "untagged_obstacle"
    best_dist = 1e9
    best_z = max(float(query_xyz[2]), float(table_z))

    for lbl, meta in tags.items():
        if lbl in excl_set:
            continue
        pos = np.asarray(meta["pos_world"], dtype=np.float64)
        he = np.asarray(meta.get("half_extents", [0.03, 0.03, 0.03]), dtype=np.float64)
        d_box = np.maximum(0.0, np.abs(query_xyz - pos) - he)
        d = float(np.linalg.norm(d_box))
        if d <= 0.14 and d < best_dist:
            best_dist = d
            best_id = str(lbl)
            best_z = float(min(pos[2] + he[2], max(pos[2] - he[2], query_xyz[2])))

    for cl in clusters:
        cpos = np.asarray(cl["centroid"], dtype=np.float64)
        if any(
            lbl in excl_set
            and lbl in tags
            and float(np.linalg.norm(cpos[:2] - np.asarray(tags[lbl]["pos_world"][:2]))) < 0.045
            for lbl in excl_set
        ):
            continue
        he = np.asarray(cl.get("half_extents", [0.03, 0.03, 0.03]), dtype=np.float64)
        d_box = np.maximum(0.0, np.abs(query_xyz - cpos) - he)
        d = float(np.linalg.norm(d_box))
        if d + 0.008 < best_dist:
            best_dist = d
            best_id = f"cluster_{cl['cluster_id']}"
            best_z = float(min(cpos[2] + he[2], max(cpos[2] - he[2], query_xyz[2])))

    return best_id, best_z
