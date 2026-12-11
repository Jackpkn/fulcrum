"""Payload-Scaled Minimum-Jerk Quintic + `SO(3)` Geodesic SLERP Trajectory Profiler.

Provides:
  1. Quintic minimum-jerk time-scaling `s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5` (`ds(0)=ds(1)=0`,
     `dds(0)=dds(1)=0`) so motion starts and finishes smoothly without bang-bang jerk.
  2. Payload-scaled duration `T_eff = T_base * sqrt(1 + m_payload / m_ref)` lowering peak
     acceleration when carrying heavy cantilevered objects (e.g. 0.279 kg 26 cm YCB plate).
  3. Quadratic-Bezier corner filleting across multi-waypoint free-space transits (`lift -> transit ->
     hover`) for continuous blended motion when `FkSweptClearanceGuard` verifies the rounded arc,
     always terminating at a strict zero-velocity stop prior to tilted approach or descent.
"""

from __future__ import annotations

import math
import numpy as np

from agent.platforms.fk_swept_guard import slerp_rot
from agent.platforms.rgbd_geometry import so3_rot_error


def quintic_min_jerk(tau: float) -> tuple[float, float]:
    """Return `(s(tau), ds_dtau(tau))` for `tau in [0, 1]`."""
    t = float(np.clip(tau, 0.0, 1.0))
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    s = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    ds = 30.0 * t2 - 60.0 * t3 + 30.0 * t4
    return s, ds


def estimate_payload_mass_kg(half_extents: list[float] | None, *, is_thin_plate: bool = False) -> float:
    """Estimate carried payload mass dynamically from 3D bounding geometry (zero magic table IDs)."""
    if is_thin_plate:
        if not half_extents:
            return 0.28
        r = 0.5 * (float(half_extents[0]) + float(half_extents[1]))
        # Ceramic plate areal density (~5.2 kg/m^2 -> 0.26m diameter plate ≈ 0.276 kg).
        return float(np.clip(math.pi * r * r * 5.2, 0.08, 0.65))
    if not half_extents or len(half_extents) < 3:
        return 0.0
    vol_m3 = 8.0 * float(half_extents[0]) * float(half_extents[1]) * float(half_extents[2])
    # Effective bulk density (~380 kg/m^3 accounting for OBB fill factor of fruit/packages).
    return float(np.clip(vol_m3 * 380.0, 0.03, 0.75))


def payload_duration_scale(payload_mass_kg: float, m_ref_kg: float = 0.22) -> float:
    """Return `sqrt(1 + m_payload / m_ref)` time-stretch factor (>= 1.0)."""
    m = max(0.0, float(payload_mass_kg))
    return math.sqrt(1.0 + m / max(1e-4, float(m_ref_kg)))


def build_blended_arc_points(
    waypoints: list[np.ndarray],
    *,
    blend_radius_m: float = 0.045,
    samples_per_corner: int = 5,
) -> list[np.ndarray]:
    """Insert smooth quadratic-Bezier corner fillets at interior via-points of `waypoints`."""
    pts = [np.asarray(p, dtype=np.float64).copy() for p in waypoints]
    if len(pts) <= 2 or blend_radius_m <= 1e-4:
        return pts

    out: list[np.ndarray] = [pts[0]]
    for i in range(1, len(pts) - 1):
        prev_p = pts[i - 1]
        cur_p = pts[i]
        next_p = pts[i + 1]
        v_in = cur_p - prev_p
        v_out = next_p - cur_p
        d_in = float(np.linalg.norm(v_in))
        d_out = float(np.linalg.norm(v_out))
        if d_in < 0.015 or d_out < 0.015:
            out.append(cur_p)
            continue
        rb = min(float(blend_radius_m), 0.38 * d_in, 0.38 * d_out)
        a_pt = cur_p - (v_in / d_in) * rb
        b_pt = cur_p + (v_out / d_out) * rb
        n_c = max(3, int(samples_per_corner))
        for k in range(n_c + 1):
            u = k / float(n_c)
            om = 1.0 - u
            bezier = (om * om) * a_pt + (2.0 * om * u) * cur_p + (u * u) * b_pt
            out.append(bezier)
    out.append(pts[-1])
    return out


class QuinticSlerpProfiler:
    """Evaluates `(p_ref(step), v_ff(step), R_ref(step))` along a blended 3D polyline."""

    def __init__(
        self,
        polyline: list[np.ndarray],
        rot_start: np.ndarray,
        rot_end: np.ndarray,
        *,
        nominal_speed_m_s: float = 0.42,
        control_freq_hz: float = 20.0,
        payload_mass_kg: float = 0.0,
    ) -> None:
        pts = [np.asarray(p, dtype=np.float64).copy() for p in polyline]
        if len(pts) < 2:
            pts = [pts[0], pts[0].copy()]
        self._pts = pts
        self._r0 = rot_start.copy()
        self._r1 = rot_end.copy()

        seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
        self._cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self._total_len = float(self._cum[-1])

        ang_rad = float(np.linalg.norm(so3_rot_error(self._r1, self._r0)))
        scale = payload_duration_scale(payload_mass_kg)
        t_trans = self._total_len / max(0.05, float(nominal_speed_m_s))
        t_rot = ang_rad / 1.9
        duration_s = max(0.30, max(t_trans, t_rot) * scale)
        self.horizon_steps = max(6, int(math.ceil(duration_s * float(control_freq_hz))))
        self._dt = 1.0 / float(control_freq_hz)
        self._duration_s = self.horizon_steps * self._dt

    def sample(self, step_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pos_ref, vel_ref_m_s, rot_ref)` at `step_idx` (`>= horizon_steps` clamps to goal)."""
        tau = min(1.0, max(0.0, (int(step_idx) + 1) / float(self.horizon_steps)))
        s, ds_dtau = quintic_min_jerk(tau)
        r_ref = slerp_rot(self._r0, self._r1, s)

        if self._total_len < 1e-6:
            return self._pts[-1], np.zeros(3, dtype=np.float64), r_ref

        arc_s = s * self._total_len
        idx = int(np.searchsorted(self._cum, arc_s, side="right")) - 1
        idx = max(0, min(len(self._pts) - 2, idx))
        seg_len = max(1e-6, float(self._cum[idx + 1] - self._cum[idx]))
        local_u = float(np.clip((arc_s - float(self._cum[idx])) / seg_len, 0.0, 1.0))
        seg_vec = self._pts[idx + 1] - self._pts[idx]
        p_ref = self._pts[idx] + local_u * seg_vec
        tangent = seg_vec / seg_len
        speed_m_s = (self._total_len * ds_dtau) / max(1e-4, self._duration_s)
        v_ref = tangent * speed_m_s
        return p_ref, v_ref, r_ref
