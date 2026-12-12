"""Whole-wrist & payload `SO(3)` swept-volume guard over the Rust arm mirror.

Evaluates interpolated `(position, SO(3) SLERP)` waypoints along proposed transits, blend arcs and
tilted descents. IK and link capsules come from Rust (`fulcrum-mujoco` arm mirror of the live MuJoCo
model); the capsule-vs-depth clearance runs in Rust too. Python keeps only sampling and attribution.

Sweeps `link5..link7`, the wide wrist/palm housing, sliding fingers, AND any carried 3D payload
against live RGB-D depth via Fulcrum's ARM64 NEON SIMD kernel, returning structured actionable
refusals (`REFUSED: <link> collides with <obstacle_id> at z=<z>m`).
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import math
from typing import Any

import numpy as np

from agent.platforms.base import NATIVE_LIB, NativeRgbdPerception, RgbdFrame, RobotProfile, native_lib_path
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


class RustArmMirror:
    """`ctypes` handle to the Rust kinematic arm mirror (`fulcrum-mujoco` `c_abi.rs`) built from the live
    MuJoCo model: IK and collision capsules come from Rust; Python only reads `qpos` from the simulator."""

    KIND_PROXIMAL, KIND_DISTAL, KIND_HAND, KIND_FINGER = 0, 1, 2, 3
    _MAX_CAPS = 64

    def __init__(self, model_xml: str, ee_site: str, frame: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        # `frame` = (R, t): world <- adapter frame. The mirror works in MuJoCo world coordinates; poses cross
        # into / out of the adapter's frame here so callers never see the difference.
        self._frame = frame
        self._lib = _arm_lib()
        err = ctypes.create_string_buffer(512)
        self._h = self._lib.fulcrum_arm_create(model_xml.encode(), ee_site.encode(), err, len(err))
        if not self._h:
            raise RuntimeError(f"Rust arm mirror failed to load the MuJoCo model: {err.value.decode()}")
        arm_adr = (ctypes.c_int32 * 8)()
        fin_adr = (ctypes.c_int32 * 2)()
        n_f, n_c = ctypes.c_uint32(), ctypes.c_uint32()
        kinds = (ctypes.c_uint8 * self._MAX_CAPS)()
        dof = self._lib.fulcrum_arm_layout(self._h, arm_adr, fin_adr, ctypes.byref(n_f), ctypes.byref(n_c), kinds, self._MAX_CAPS)
        if dof <= 0 or n_c.value > self._MAX_CAPS:
            raise RuntimeError(f"Rust arm mirror reported an invalid layout (dof={dof}, capsules={n_c.value})")
        self.dof = int(dof)
        self.arm_qpos_adr = np.asarray(arm_adr[: self.dof], dtype=np.int64)
        self.finger_qpos_adr = np.asarray(fin_adr[: n_f.value], dtype=np.int64)
        self.kinds = np.asarray(kinds[: n_c.value], dtype=np.uint8)
        name_buf = ctypes.create_string_buffer(64)
        self.names: list[str] = []
        for i in range(n_c.value):
            self._lib.fulcrum_arm_capsule_name(self._h, i, name_buf, len(name_buf))
            self.names.append(name_buf.value.decode())
        self._caps = np.zeros((self._MAX_CAPS, 7), dtype=np.float32)

    def __del__(self) -> None:
        if getattr(self, "_h", None):
            self._lib.fulcrum_arm_destroy(self._h)
            self._h = None

    def _pos_in(self, p: np.ndarray) -> np.ndarray:
        return p if self._frame is None else self._frame[0] @ p + self._frame[1]

    def _rot_in(self, r: np.ndarray) -> np.ndarray:
        return r if self._frame is None else self._frame[0] @ r

    def _pos_out(self, p: np.ndarray) -> np.ndarray:
        return p if self._frame is None else (p - self._frame[1]) @ self._frame[0]

    def _rot_out(self, r: np.ndarray) -> np.ndarray:
        return r if self._frame is None else self._frame[0].T @ r

    def capsules(self, q: np.ndarray, finger_q: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World capsules `(N, 7)` plus end-effector `(pos, rot)` at arm joints `q`."""
        qa = np.ascontiguousarray(q, dtype=np.float64)
        fq = None if finger_q is None else np.ascontiguousarray(finger_q, dtype=np.float64)
        pos = np.zeros(3, dtype=np.float64)
        rot = np.zeros((3, 3), dtype=np.float64)
        n = self._lib.fulcrum_arm_capsules(
            self._h, _f64(qa), None if fq is None else _f64(fq), self._caps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._MAX_CAPS, _f64(pos), _f64(rot),
        )  # fmt: skip
        if n < 0:
            raise RuntimeError("fulcrum_arm_capsules failed")
        caps = self._caps[:n].copy()
        if self._frame is not None:
            caps[:, 0:3] = self._pos_out(caps[:, 0:3].astype(np.float64))
            caps[:, 3:6] = self._pos_out(caps[:, 3:6].astype(np.float64))
        return caps, self._pos_out(pos), self._rot_out(rot)

    def sync_qpos(self, qpos: np.ndarray) -> None:
        """Full live joint state, so the arm sits on its real platform pose (mobile base, torso)."""
        q = np.ascontiguousarray(qpos, dtype=np.float64)
        if self._lib.fulcrum_arm_sync_qpos(self._h, _f64(q), q.size) != 0:
            raise RuntimeError(f"fulcrum_arm_sync_qpos rejected a qpos of length {q.size}")

    def ik(self, q_seed: np.ndarray, pos: np.ndarray, rot: np.ndarray, max_iters: int) -> np.ndarray:
        seed = np.ascontiguousarray(q_seed, dtype=np.float64)
        p = np.ascontiguousarray(self._pos_in(np.asarray(pos, dtype=np.float64)), dtype=np.float64)
        r = np.ascontiguousarray(self._rot_in(np.asarray(rot, dtype=np.float64)), dtype=np.float64)
        out = np.zeros(self.dof, dtype=np.float64)
        if self._lib.fulcrum_arm_ik(self._h, _f64(seed), _f64(p), _f64(r), int(max_iters), _f64(out)) < 0.0:
            raise RuntimeError("fulcrum_arm_ik rejected its input")
        return out

    def reposture_path(
        self, q_now: np.ndarray, q_nominal: np.ndarray, pos: np.ndarray, rot: np.ndarray, max_dq_per_step: float
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Joint-space recovery path `[(q, ee_pos, ee_rot)]` into the IK solution for `(pos, rot)`; `[]` if none."""
        world_pos = self._pos_in(np.asarray(pos, dtype=np.float64))
        world_rot = self._rot_in(np.asarray(rot, dtype=np.float64))
        args = [np.ascontiguousarray(v, dtype=np.float64) for v in (q_now, q_nominal, world_pos, world_rot)]
        cap = 64
        while True:
            oq, op, orot = np.zeros((cap, self.dof)), np.zeros((cap, 3)), np.zeros((cap, 3, 3))
            n = self._lib.fulcrum_arm_reposture(self._h, *(_f64(a) for a in args), float(max_dq_per_step),
                                                _f64(oq), _f64(op), _f64(orot), cap)  # fmt: skip
            if n >= 0:
                return [(oq[k], self._pos_out(op[k]), self._rot_out(orot[k])) for k in range(n)]
            cap = -n


_F64P = ctypes.POINTER(ctypes.c_double)


def _f64(a: np.ndarray) -> ctypes._Pointer:
    return a.ctypes.data_as(_F64P)


@lru_cache(maxsize=1)
def _arm_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(native_lib_path(NATIVE_LIB)))
    lib.fulcrum_arm_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.fulcrum_arm_create.restype = ctypes.c_void_p
    lib.fulcrum_arm_destroy.argtypes = [ctypes.c_void_p]
    lib.fulcrum_arm_layout.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                                       ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                                       ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32]  # fmt: skip
    lib.fulcrum_arm_layout.restype = ctypes.c_int32
    lib.fulcrum_arm_capsule_name.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]
    lib.fulcrum_arm_capsule_name.restype = ctypes.c_int32
    lib.fulcrum_arm_capsules.argtypes = [ctypes.c_void_p, _F64P, _F64P, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                                         _F64P, _F64P]  # fmt: skip
    lib.fulcrum_arm_capsules.restype = ctypes.c_int32
    lib.fulcrum_arm_ik.argtypes = [ctypes.c_void_p, _F64P, _F64P, _F64P, ctypes.c_uint32, _F64P]
    lib.fulcrum_arm_ik.restype = ctypes.c_double
    lib.fulcrum_arm_sync_qpos.argtypes = [ctypes.c_void_p, _F64P, ctypes.c_uint32]
    lib.fulcrum_arm_sync_qpos.restype = ctypes.c_int32
    lib.fulcrum_arm_reposture.argtypes = [ctypes.c_void_p, _F64P, _F64P, _F64P, _F64P, ctypes.c_double,
                                          _F64P, _F64P, _F64P, ctypes.c_uint32]  # fmt: skip
    lib.fulcrum_arm_reposture.restype = ctypes.c_int32
    return lib


class FkSweptClearanceGuard:
    """`SO(3)` swept-volume collision checker with obstacle attribution, backed by the Rust arm mirror."""

    def __init__(self, sim: Any, grip_site_id: int) -> None:
        self._sim = sim
        site = sim.model.site_id2name(int(grip_site_id))
        self.mirror = RustArmMirror(sim.model.get_xml(), str(site), getattr(sim, "frame", None))
        self._swept = self.mirror.kinds != RustArmMirror.KIND_PROXIMAL

    def _live_q(self) -> tuple[np.ndarray, np.ndarray]:
        qpos = np.asarray(self._sim.data.qpos, dtype=np.float64)
        self.mirror.sync_qpos(qpos)
        return qpos[self.mirror.arm_qpos_adr], qpos[self.mirror.finger_qpos_adr]

    def live_capsules(self, *, include_fingers: bool = False) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Robot capsules `(N, 7)` at the live joint state, their names, and kinds.

        Fingers are left out by default: depth masking and the skills were calibrated on arm + hand only.
        """
        q, fq = self._live_q()
        caps, _, _ = self.mirror.capsules(q, fq)
        keep = np.ones(len(caps), dtype=bool) if include_fingers else self.mirror.kinds != RustArmMirror.KIND_FINGER
        names = [n for n, k in zip(self.mirror.names, keep) if k]
        return caps[keep], names, self.mirror.kinds[keep]

    def _swept_capsules_at(
        self, q: np.ndarray, payload_local: list[tuple[np.ndarray, np.ndarray, float]] | None
    ) -> tuple[list[list[float]], list[str]]:
        caps, s_pos, s_rot = self.mirror.capsules(q, self._live_q()[1])
        out = [list(map(float, c)) for c in caps[self._swept]]
        names = [n for n, keep in zip(self.mirror.names, self._swept) if keep]
        for lp0, lp1, lr in payload_local or []:
            wp0, wp1 = s_pos + s_rot @ lp0, s_pos + s_rot @ lp1
            out.append([*map(float, wp0), *map(float, wp1), float(lr)])
            names.append("held_payload")
        return out, names

    def capsules_at_pose(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Swept robot capsules `(N, 7)` after IK to the EE pose `(pos, rot)`, seeded from the live joints."""
        q_live, _ = self._live_q()
        q = self.mirror.ik(q_live, np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64), 25)
        caps, names = self._swept_capsules_at(q, None)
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
        q_live, _ = self._live_q()
        # Mask the current robot + currently held payload so the held object's own depth pixels are ignored.
        cur_caps_arr, _, _ = self.live_capsules()
        held_midair_aabb: list[float] | None = None
        mask_payload = current_payload_mask if current_payload_mask is not None else payload_local
        if mask_payload:
            init_caps_list, _ = self._swept_capsules_at(q_live, mask_payload)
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
            pts = [self.mirror.capsules(q_live, None)[1]] + pts
        q_k = q_live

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
                    q_k = self.mirror.ik(q_k, p_k, r_k, 10)
                    c_k, n_k = self._swept_capsules_at(q_k, payload_local)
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
                q_k = self.mirror.ik(q_k, p_k, r_k, 10)
                c_k, n_k = self._swept_capsules_at(q_k, payload_local)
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
