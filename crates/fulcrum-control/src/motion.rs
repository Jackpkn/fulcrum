//! Smooth Cartesian motion timing: minimum-jerk time scaling along a corner-blended polyline
//! with geodesic `SO(3)` orientation interpolation, stretched by carried payload mass.
//!
//! `s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5` has zero velocity and acceleration at both ends,
//! so every motion starts and stops without a jerk spike.

use nalgebra::{DMatrix, DVector, Matrix3, Rotation3, Vector3};

/// Minimum segment length (m) at a corner below which the corner is kept sharp.
const MIN_BLEND_SEGMENT_M: f64 = 0.015;
/// Fraction of each adjacent segment a corner fillet may consume.
const MAX_BLEND_FRACTION: f64 = 0.38;
/// Peak orientation rate (rad/s) used to time pure rotations.
const ROT_RATE_RAD_S: f64 = 1.9;
/// Shortest allowed motion duration (s).
const MIN_DURATION_S: f64 = 0.30;
/// Fewest control steps in any motion.
const MIN_STEPS: usize = 6;

/// `(s, ds/dtau)` of the quintic minimum-jerk profile at `tau` (clamped to `[0, 1]`).
pub fn quintic_min_jerk(tau: f64) -> (f64, f64) {
    let t = tau.clamp(0.0, 1.0);
    let (t2, t3) = (t * t, t * t * t);
    let (t4, t5) = (t3 * t, t3 * t2);
    (
        10.0 * t3 - 15.0 * t4 + 6.0 * t5,
        30.0 * t2 - 60.0 * t3 + 30.0 * t4,
    )
}

/// Time-stretch factor `sqrt(1 + m / m_ref)`: heavier payloads move slower, lowering peak force.
pub fn payload_duration_scale(payload_mass_kg: f64, ref_mass_kg: f64) -> f64 {
    (1.0 + payload_mass_kg.max(0.0) / ref_mass_kg.max(1e-4)).sqrt()
}

/// Replace each interior corner with a quadratic-Bezier fillet of at most `radius_m`.
pub fn blend_corners(
    points: &[Vector3<f64>],
    radius_m: f64,
    samples_per_corner: usize,
) -> Vec<Vector3<f64>> {
    if points.len() <= 2 || radius_m <= 1e-4 {
        return points.to_vec();
    }
    let n = samples_per_corner.max(3);
    let mut out = vec![points[0]];
    for w in points.windows(3) {
        let (prev, cur, next) = (w[0], w[1], w[2]);
        let (v_in, v_out) = (cur - prev, next - cur);
        let (d_in, d_out) = (v_in.norm(), v_out.norm());
        if d_in < MIN_BLEND_SEGMENT_M || d_out < MIN_BLEND_SEGMENT_M {
            out.push(cur);
            continue;
        }
        let r = radius_m
            .min(MAX_BLEND_FRACTION * d_in)
            .min(MAX_BLEND_FRACTION * d_out);
        let a = cur - v_in / d_in * r;
        let b = cur + v_out / d_out * r;
        out.extend((0..=n).map(|k| {
            let u = k as f64 / n as f64;
            let om = 1.0 - u;
            a * (om * om) + cur * (2.0 * om * u) + b * (u * u)
        }));
    }
    out.push(points[points.len() - 1]);
    out
}

/// Timing inputs for one motion.
#[derive(Debug, Clone, Copy)]
pub struct MotionTiming {
    pub nominal_speed_m_s: f64,
    pub control_freq_hz: f64,
    pub payload_mass_kg: f64,
    pub payload_ref_mass_kg: f64,
}

/// One control-step reference: position, feed-forward velocity, orientation.
#[derive(Debug, Clone, Copy)]
pub struct MotionSample {
    pub pos: Vector3<f64>,
    pub vel: Vector3<f64>,
    pub rot: Matrix3<f64>,
}

/// A fully timed trajectory, sampled once per control step.
pub struct TimedTrajectory {
    pts: Vec<Vector3<f64>>,
    cum: Vec<f64>,
    r0: Rotation3<f64>,
    r1: Rotation3<f64>,
    duration_s: f64,
    pub horizon_steps: usize,
}

impl TimedTrajectory {
    pub fn new(
        polyline: &[Vector3<f64>],
        rot_start: Matrix3<f64>,
        rot_end: Matrix3<f64>,
        timing: MotionTiming,
    ) -> Self {
        let pts = match polyline.len() {
            0 => vec![Vector3::zeros(); 2],
            1 => vec![polyline[0]; 2],
            _ => polyline.to_vec(),
        };
        let mut cum = Vec::with_capacity(pts.len());
        cum.push(0.0);
        for w in pts.windows(2) {
            cum.push(cum[cum.len() - 1] + (w[1] - w[0]).norm());
        }
        // A top-down tool pose is a half-turn. Iterative projection from
        // identity can stop at identity because the skew residual is zero.
        let rotation = |m: Matrix3<f64>| {
            if m.is_special_orthogonal(1e-9) {
                Rotation3::from_matrix_unchecked(m)
            } else {
                Rotation3::from_matrix(&m)
            }
        };
        let r0 = rotation(rot_start);
        let r1 = rotation(rot_end);
        let total = cum[cum.len() - 1];
        let t_trans = total / timing.nominal_speed_m_s.max(0.05);
        let t_rot = r0.angle_to(&r1) / ROT_RATE_RAD_S;
        let scale = payload_duration_scale(timing.payload_mass_kg, timing.payload_ref_mass_kg);
        let duration = (t_trans.max(t_rot) * scale).max(MIN_DURATION_S);
        let freq = timing.control_freq_hz.max(1.0);
        let horizon_steps = ((duration * freq).ceil() as usize).max(MIN_STEPS);
        Self {
            pts,
            cum,
            r0,
            r1,
            duration_s: horizon_steps as f64 / freq,
            horizon_steps,
        }
    }

    /// Reference at `step` (steps past the horizon clamp to the goal).
    pub fn sample(&self, step: usize) -> MotionSample {
        let tau = ((step + 1) as f64 / self.horizon_steps as f64).min(1.0);
        let (s, ds) = quintic_min_jerk(tau);
        let rot = self.r0.slerp(&self.r1, s).into_inner();
        let total = self.cum[self.cum.len() - 1];
        if total < 1e-6 {
            return MotionSample {
                pos: self.pts[self.pts.len() - 1],
                vel: Vector3::zeros(),
                rot,
            };
        }
        let arc = s * total;
        let idx = self
            .cum
            .partition_point(|&c| c <= arc)
            .saturating_sub(1)
            .min(self.pts.len() - 2);
        let seg = self.pts[idx + 1] - self.pts[idx];
        let seg_len = (self.cum[idx + 1] - self.cum[idx]).max(1e-6);
        let u = ((arc - self.cum[idx]) / seg_len).clamp(0.0, 1.0);
        let speed = total * ds / self.duration_s.max(1e-4);
        MotionSample {
            pos: self.pts[idx] + seg * u,
            vel: seg / seg_len * speed,
            rot,
        }
    }
}

/// Standard gravity.
pub const GRAVITY_M_S2: f64 = 9.80665;

/// Held payload mass from the arm's external joint torques (gravity, inertia, actuation and joint
/// friction already removed by the platform) and the end-effector Jacobian (`6 x dof`, linear rows
/// first). Solves `J^T W = tau_ext` for the external wrench `W` in least squares; the payload's
/// weight is the downward force, so `m = -F_z / g`. `None` if the system is degenerate.
pub fn payload_mass_from_joint_torques(jac6: &DMatrix<f64>, tau_ext: &DVector<f64>) -> Option<f64> {
    if jac6.nrows() != 6 || jac6.ncols() != tau_ext.len() {
        return None;
    }
    let wrench = jac6.transpose().svd(true, true).solve(tau_ext, 1e-9).ok()?;
    Some(-wrench[2] / GRAVITY_M_S2)
}

/// Payload mass prior from the measured bounding box, used before the load can be weighed
/// (e.g. to time the lift itself). Coarse densities: bulk fill of fruit/packages, ceramic plate.
pub fn estimate_payload_mass_kg(half_extents: [f64; 3], is_thin_plate: bool) -> f64 {
    const BULK_DENSITY_KG_M3: f64 = 380.0;
    const PLATE_AREAL_DENSITY_KG_M2: f64 = 5.2;
    if is_thin_plate {
        let r = 0.5 * (half_extents[0] + half_extents[1]);
        return (std::f64::consts::PI * r * r * PLATE_AREAL_DENSITY_KG_M2).clamp(0.08, 0.65);
    }
    let volume = 8.0 * half_extents[0] * half_extents[1] * half_extents[2];
    (volume * BULK_DENSITY_KG_M3).clamp(0.03, 0.75)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timing(payload: f64) -> MotionTiming {
        MotionTiming {
            nominal_speed_m_s: 0.5,
            control_freq_hz: 20.0,
            payload_mass_kg: payload,
            payload_ref_mass_kg: 0.22,
        }
    }

    #[test]
    fn top_down_yaw_keeps_fingers_pointing_down() {
        let down = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
        let start = Rotation3::from_axis_angle(&Vector3::z_axis(), 1.57) * down;
        for yaw in [0.0, 0.3242, -0.8, 2.6] {
            let goal = Rotation3::from_axis_angle(&Vector3::z_axis(), yaw) * down;
            let path = TimedTrajectory::new(&[], start, goal, timing(0.0));
            for k in 0..path.horizon_steps {
                assert!((path.sample(k).rot * Vector3::z() + Vector3::z()).norm() < 1e-9);
            }
            assert!((path.sample(path.horizon_steps - 1).rot - goal).norm() < 1e-9);
        }
    }

    #[test]
    fn min_jerk_starts_and_ends_at_rest() {
        assert_eq!(quintic_min_jerk(0.0), (0.0, 0.0));
        let (s1, ds1) = quintic_min_jerk(1.0);
        assert!((s1 - 1.0).abs() < 1e-12 && ds1.abs() < 1e-12);
        assert!((quintic_min_jerk(0.5).0 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn trajectory_reaches_goal_and_heavier_payload_is_slower() {
        let line = [Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.3, 0.0, 0.0)];
        let r_end = Rotation3::from_euler_angles(0.0, 0.0, 1.0).into_inner();
        let light = TimedTrajectory::new(&line, Matrix3::identity(), r_end, timing(0.0));
        let heavy = TimedTrajectory::new(&line, Matrix3::identity(), r_end, timing(0.5));
        assert!(heavy.horizon_steps > light.horizon_steps);
        let end = light.sample(light.horizon_steps - 1);
        assert!((end.pos - line[1]).norm() < 1e-9 && end.vel.norm() < 1e-9);
        assert!((end.rot - r_end).norm() < 1e-9);
    }

    #[test]
    fn weight_is_recovered_from_joint_torques_of_any_arm() {
        // Generic full-rank 7-dof Jacobian: a 0.4 kg load hanging at the EE produces tau = J^T [0,0,-m g,0,0,0].
        let jac = DMatrix::from_fn(6, 7, |r, c| (((r * 7 + c) as f64).powi(2) * 0.37).sin());
        let w = DVector::from_vec(vec![0.0, 0.0, -0.4 * GRAVITY_M_S2, 0.0, 0.0, 0.0]);
        let tau = jac.transpose() * w;
        let m = payload_mass_from_joint_torques(&jac, &tau).unwrap();
        assert!((m - 0.4).abs() < 1e-9, "{m}");
        assert!(payload_mass_from_joint_torques(&jac, &DVector::zeros(6)).is_none());
    }

    #[test]
    fn corner_blend_stays_inside_the_corner() {
        let pts = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.2, 0.0, 0.0),
            Vector3::new(0.2, 0.2, 0.0),
        ];
        let out = blend_corners(&pts, 0.04, 5);
        assert_eq!(out.first(), Some(&pts[0]));
        assert_eq!(out.last(), Some(&pts[2]));
        assert!(out.iter().all(|p| p.x <= 0.2 + 1e-12 && p.y >= -1e-12));
        assert!(!out.contains(&pts[1]));
    }
}
