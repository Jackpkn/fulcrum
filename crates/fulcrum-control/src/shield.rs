//! 1 kHz safety shield: the robot always keeps a certified way to stop.
//!
//! Every control tick, the nominal torque from any controller (operational-space fabric, live
//! target interception, learned or VLM-composed skills) is accepted only if, after applying it for
//! one tick, the arm can still brake to rest along a straight C-space stopping segment that the
//! `SweptVerifier` certifies collision-free under the active `ObstacleScope`. Otherwise the shield
//! substitutes maximal synchronized braking, whose stopping segment was certified on the previous
//! tick. Safety therefore becomes an invariant of the control loop instead of a property of the
//! planner: corner blending, live target offsets, and controller tracking error can no longer
//! carry the arm into unverified space (speed-and-separation monitoring in the spirit of
//! ISO/TS 15066, computed against the live perceived obstacle model).
//!
//! Stated modeling assumptions (no hidden fallbacks):
//! * obstacles are quasi-static between perception refreshes (moving tracked objects are handled
//!   by the planner/tracker layer, not here);
//! * braking capability is evaluated from the live `M(q)` and `h(q, qdot)` at the start of the
//!   stop, i.e. inertia/gravity variation during a stop of a few tens of milliseconds is neglected.

use crate::backend::{ArmState, RobotBackend};
use crate::swept::{HeldVolume, ObstacleScope, ObstacleSet, SweptVerifier, segment_motion_bound_m};
use fulcrum_memory::WorldMemory;
use fulcrum_types::{RobotSpec, SafetyFault, SpatialConfig};
use nalgebra::{DMatrix, DVector};

/// Bisection steps when blending toward the nominal torque (resolution 2^-steps of the torque gap).
const SCALE_BISECTION_STEPS: usize = 5;

/// A full hand stops no harder than this (m/s²): at full power the motors stop the hand within a few milliseconds, and
/// what it holds flies on. From 0.5 m/s this takes 3 cm.
const FULL_HAND_M_S2: f64 = 4.0;
/// Such a stop is good enough if it ends this far from everything (m).
const LEAST_GAP_M: f32 = 0.002;
/// The way to a gentle stop is looked at in so many places.
const STOP_CHECKS: usize = 4;

/// Outcome of one shield evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShieldAction {
    /// Nominal torque certified and applied unchanged.
    Nominal,
    /// Nominal torque partially applied (largest certified blend toward braking).
    Scaled(SafetyFault),
    /// Nominal torque rejected; synchronized braking applied. Carries the blocking constraint.
    Brake(SafetyFault),
}

pub struct SafetyShield {
    obs: ObstacleSet,
    /// Conservative lower bound of the environment/self margins at `margin_q`.
    cached_env_margin_m: f32,
    cached_self_margin_m: f32,
    margin_q: Vec<f64>,
    /// Intrusion floor fixed when armed: a motion that starts inside a violation (e.g. lifting an
    /// object out of a tight gap) may continue only while no margin drops below the starting
    /// value minus one certification step. The floor never ratchets downward.
    floor_env_m: f32,
    floor_self_m: f32,
    pub interventions: u32,
    pub last_brake_fault: Option<SafetyFault>,
}

impl SafetyShield {
    /// Snapshot the obstacle model for `scope` and register the starting configuration.
    pub fn arm(
        mem: &WorldMemory,
        scope: ObstacleScope<'_>,
        held: Option<HeldVolume>,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
    ) -> Self {
        let obs = ObstacleSet::from_memory(mem, scope, held);
        let q = backend.state().q;
        let c = verifier.clearance_at(backend, &q, &obs, held, &mem.cfg);
        let init_floor = |margin: f32| {
            if margin >= 0.0 {
                0.0
            } else {
                margin - mem.cfg.ccd_sweep_step_m
            }
        };
        Self {
            obs,
            cached_env_margin_m: c.env_margin_m,
            cached_self_margin_m: c.self_margin_m,
            floor_env_m: init_floor(c.env_margin_m),
            floor_self_m: init_floor(c.self_margin_m),
            margin_q: q,
            interventions: 0,
            last_brake_fault: None,
        }
    }

    /// Refresh obstacles after a perception update (forces a fresh clearance evaluation).
    pub fn refresh(
        &mut self,
        mem: &WorldMemory,
        scope: ObstacleScope<'_>,
        held: Option<HeldVolume>,
    ) {
        self.obs.rebuild(mem, scope, held);
        self.cached_env_margin_m = f32::NEG_INFINITY;
        self.cached_self_margin_m = f32::NEG_INFINITY;
    }

    pub fn obstacles(&self) -> &ObstacleSet {
        &self.obs
    }

    /// Filter `tau_nom`; returns the torque to apply and what the shield did.
    #[allow(clippy::too_many_arguments)]
    pub fn filter(
        &mut self,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
        spatial: &SpatialConfig,
        st: &ArmState,
        m_mat: &DMatrix<f64>,
        h_bias: &DVector<f64>,
        tau_nom: &[f64],
        held: Option<HeldVolume>,
    ) -> (Vec<f64>, ShieldAction) {
        let spec = backend.spec();
        let Some(m_chol) = m_mat.clone().cholesky() else {
            // A non-positive-definite inertia estimate means the model is invalid: stop now.
            let fault = SafetyFault::unreachable(20, [0.0; 3]);
            return (
                self.brake_torque(spec, st, m_mat, h_bias, f64::INFINITY),
                self.record_brake(fault),
            );
        };
        let gentle = held.map_or(f64::INFINITY, |_| gentle_rate(backend, st));
        let tau_nom = &shape_joint_limits(spec, st, m_mat, h_bias, &m_chol, tau_nom);
        let first_fault = match self.admissible(
            backend, verifier, spatial, st, m_mat, h_bias, &m_chol, tau_nom, held, gentle,
        ) {
            Ok(()) => return (tau_nom.to_vec(), ShieldAction::Nominal),
            Err(f) => f,
        };
        let hard = self.brake_torque(spec, st, m_mat, h_bias, f64::INFINITY);
        let soft = self.brake_torque(spec, st, m_mat, h_bias, gentle);
        // Something turned up so near that only a hard stop keeps the hand off it.
        let tau_brake = if self.would_touch(backend, verifier, spatial, st, held, gentle) {
            hard
        } else {
            soft
        };
        let blend = |alpha: f64| -> Vec<f64> {
            (0..spec.dof)
                .map(|i| tau_brake[i] + alpha * (tau_nom[i] - tau_brake[i]))
                .collect()
        };
        // Minimal intervention: largest blend toward the nominal torque that stays certified.
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        for _ in 0..SCALE_BISECTION_STEPS {
            let mid = 0.5 * (lo + hi);
            let tau = blend(mid);
            if self
                .admissible(
                    backend, verifier, spatial, st, m_mat, h_bias, &m_chol, &tau, held, gentle,
                )
                .is_ok()
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.interventions = self.interventions.saturating_add(1);
        self.last_brake_fault = Some(first_fault);
        if lo > 0.0 {
            (blend(lo), ShieldAction::Scaled(first_fault))
        } else {
            (tau_brake, ShieldAction::Brake(first_fault))
        }
    }

    /// Whether applying `tau` for one tick keeps a certified synchronized stop available.
    #[allow(clippy::too_many_arguments)]
    fn admissible(
        &mut self,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
        spatial: &SpatialConfig,
        st: &ArmState,
        m_mat: &DMatrix<f64>,
        h_bias: &DVector<f64>,
        m_chol: &nalgebra::Cholesky<f64, nalgebra::Dyn>,
        tau: &[f64],
        held: Option<HeldVolume>,
        most_rate: f64,
    ) -> Result<(), SafetyFault> {
        let spec = backend.spec();
        let dt = spec.control_dt_s;
        let qdd = m_chol.solve(&(DVector::from_column_slice(tau) - h_bias));
        let qd_next: Vec<f64> = (0..spec.dof).map(|j| st.qdot[j] + dt * qdd[j]).collect();
        let q_next: Vec<f64> = (0..spec.dof).map(|j| st.q[j] + dt * qd_next[j]).collect();
        let q_stop = stopping_config(spec, m_mat, h_bias, &q_next, &qd_next, most_rate)?;
        if let Some(fault) =
            joint_limit_violation(spec, &st.q, &st.qdot, &q_next, &qd_next, &q_stop)
        {
            return Err(fault);
        }
        self.certify(backend, verifier, spatial, &st.q, &q_next, &q_stop, held)
    }

    fn record_brake(&mut self, fault: SafetyFault) -> ShieldAction {
        self.interventions = self.interventions.saturating_add(1);
        self.last_brake_fault = Some(fault);
        ShieldAction::Brake(fault)
    }

    /// Certify `q -> q_next -> q_stop`. Uses a single cached clearance whenever its propagated
    /// lower bound already covers the total motion; otherwise runs full conservative advancement.
    #[allow(clippy::too_many_arguments)]
    fn certify(
        &mut self,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
        spatial: &SpatialConfig,
        q: &[f64],
        q_next: &[f64],
        q_stop: &[f64],
        held: Option<HeldVolume>,
    ) -> Result<(), SafetyFault> {
        let spec = backend.spec();
        let drift = segment_motion_bound_m(spec, &self.margin_q, q, held) as f32;
        let travel = (segment_motion_bound_m(spec, q, q_next, held)
            + segment_motion_bound_m(spec, q_next, q_stop, held)) as f32;
        let env = self.cached_env_margin_m - drift;
        let slf = self.cached_self_margin_m - 2.0 * drift;
        if env >= travel && slf >= 2.0 * travel {
            return Ok(());
        }

        // Fresh evaluation at the current configuration; ratchet the intrusion floor strictly
        // upward as clearance improves so once the arm leaves an intrusion it can never re-enter.
        let c = verifier.clearance_at(backend, q, &self.obs, held, spatial);
        self.cached_env_margin_m = c.env_margin_m;
        self.cached_self_margin_m = c.self_margin_m;
        self.margin_q = q.to_vec();
        let cur_floor_env = if c.env_margin_m >= 0.0 {
            0.0
        } else {
            c.env_margin_m - spatial.ccd_sweep_step_m
        };
        let cur_floor_self = if c.self_margin_m >= 0.0 {
            0.0
        } else {
            c.self_margin_m - spatial.ccd_sweep_step_m
        };
        self.floor_env_m = self.floor_env_m.max(cur_floor_env);
        self.floor_self_m = self.floor_self_m.max(cur_floor_self);
        if c.env_margin_m >= travel && c.self_margin_m >= 2.0 * travel {
            return Ok(());
        }
        if c.env_margin_m < 0.0 || c.self_margin_m < 0.0 {
            // Inside a pre-existing intrusion: accept a tick only if the current, next, and
            // stopping configurations all stay above the floor fixed when the shield was armed.
            let fault = c
                .into_result()
                .err()
                .unwrap_or(SafetyFault::swept_collision(0, c.min_distance_m, 0.0));
            if c.env_margin_m < self.floor_env_m || c.self_margin_m < self.floor_self_m {
                return Err(fault);
            }
            for probe_q in [q_next, q_stop] {
                let p = verifier.clearance_at(backend, probe_q, &self.obs, held, spatial);
                if p.env_margin_m < self.floor_env_m || p.self_margin_m < self.floor_self_m {
                    return Err(fault);
                }
            }
            return Ok(());
        }
        verifier.verify_segment(backend, q, q_next, &self.obs, held, spatial)?;
        verifier.verify_segment(backend, q_next, q_stop, &self.obs, held, spatial)?;
        Ok(())
    }

    /// Whether the arm would touch something if it braked no faster than at `rate`. Only a full hand asks.
    fn would_touch(
        &self,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
        spatial: &SpatialConfig,
        st: &ArmState,
        held: Option<HeldVolume>,
        rate: f64,
    ) -> bool {
        if held.is_none() || !rate.is_finite() {
            return false;
        }
        // Something thin may stand halfway.
        (1..=STOP_CHECKS).any(|k| {
            let share = 0.5 * k as f64 / STOP_CHECKS as f64;
            let there: Vec<f64> = (st.q.iter().zip(&st.qdot))
                .map(|(q, v)| q + share * v / rate)
                .collect();
            let there = verifier.clearance_at(backend, &there, &self.obs, held, spatial);
            there.min_distance_m <= LEAST_GAP_M
        })
    }

    /// Synchronized braking `qdd = -c * qdot` from the current state, as fast as the motors can but at most at
    /// `most_rate`.
    fn brake_torque(
        &self,
        spec: &RobotSpec,
        st: &ArmState,
        m_mat: &DMatrix<f64>,
        h_bias: &DVector<f64>,
        most_rate: f64,
    ) -> Vec<f64> {
        let qd = DVector::from_column_slice(&st.qdot);
        let c = max_brake_rate(spec, m_mat, h_bias, &qd)
            .unwrap_or(0.0)
            .min(most_rate)
            .min(1.0 / spec.control_dt_s);
        let tau = h_bias - m_mat * &qd * c;
        (0..spec.dof)
            .map(|i| tau[i].clamp(-spec.torque_limits_nm[i], spec.torque_limits_nm[i]))
            .collect()
    }
}

/// Project the nominal torque onto joint velocity and position limits in acceleration space.
///
/// Each joint's next-tick velocity is clamped to `+-max_joint_vel`, and toward a position limit to
/// the braking-reachable speed `sqrt(2 * a_j * d_j)` where `d_j` is the remaining distance and
/// `a_j = (tau_lim_j - |h_j|) / M_jj` the joint's own deceleration capability (cross-coupling is
/// neglected here; the certified stopping segment remains the authoritative check). The torque is
/// then recomputed through `M(q)`.
fn shape_joint_limits(
    spec: &RobotSpec,
    st: &ArmState,
    m_mat: &DMatrix<f64>,
    h_bias: &DVector<f64>,
    m_chol: &nalgebra::Cholesky<f64, nalgebra::Dyn>,
    tau_nom: &[f64],
) -> Vec<f64> {
    let dt = spec.control_dt_s;
    let mut qdd = m_chol.solve(&(DVector::from_column_slice(tau_nom) - h_bias));
    let mut changed = false;
    for j in 0..spec.dof {
        let a_j = ((spec.torque_limits_nm[j] - h_bias[j].abs()) / m_mat[(j, j)]).max(0.0);
        let v = spec.max_joint_vel_rad_s[j];
        // Remaining travel to each limit; the discrete step itself must also not cross it.
        let d_up = (spec.q_max[j] - st.q[j]).max(0.0);
        let d_down = (st.q[j] - spec.q_min[j]).max(0.0);
        let up = v.min((2.0 * a_j * d_up).sqrt()).min(d_up / dt);
        let down = v.min((2.0 * a_j * d_down).sqrt()).min(d_down / dt);
        let lo = (-down - st.qdot[j]) / dt;
        let hi = (up - st.qdot[j]) / dt;
        let clamped = qdd[j].clamp(lo.min(hi), hi.max(lo));
        if clamped != qdd[j] {
            qdd[j] = clamped;
            changed = true;
        }
    }
    if !changed {
        return tau_nom.to_vec();
    }
    let tau = h_bias + m_mat * qdd;
    (0..spec.dof)
        .map(|i| tau[i].clamp(-spec.torque_limits_nm[i], spec.torque_limits_nm[i]))
        .collect()
}

/// Braking rate (1/s) at which the hand slows down by `FULL_HAND_M_S2`.
fn gentle_rate(backend: &dyn RobotBackend, st: &ArmState) -> f64 {
    let v = backend.forward_kinematics(&st.q).jac_p * DVector::from_column_slice(&st.qdot);
    FULL_HAND_M_S2 / v.norm().max(1e-6)
}

/// Largest `c >= 0` such that `tau = h - c * M * qdot` respects every joint torque limit, i.e. the
/// fastest synchronized stop (straight C-space stopping segment) the actuators can deliver now.
pub(crate) fn max_brake_rate(
    spec: &RobotSpec,
    m_mat: &DMatrix<f64>,
    h_bias: &DVector<f64>,
    qd: &DVector<f64>,
) -> Option<f64> {
    let mqd = m_mat * qd;
    let mut c_max = f64::INFINITY;
    for k in 0..spec.dof {
        let lim = spec.torque_limits_nm[k];
        if h_bias[k].abs() >= lim {
            return None; // cannot even hold gravity at this joint
        }
        // `-lim <= h_k - c * mqd_k <= lim` for `c >= 0` gives `c <= (lim + sign(mqd_k) * h_k) / |mqd_k|`.
        if mqd[k].abs() > f64::EPSILON {
            c_max = c_max.min((lim + mqd[k].signum() * h_bias[k]) / mqd[k].abs());
        }
    }
    Some(c_max)
}

/// End of the synchronized braking segment from `(q, qd)`: `q + qd * T / 2` with `T = 1 / c`, where `c` is as large as
/// the motors allow but at most `most_rate`.
fn stopping_config(
    spec: &RobotSpec,
    m_mat: &DMatrix<f64>,
    h_bias: &DVector<f64>,
    q: &[f64],
    qd: &[f64],
    most_rate: f64,
) -> Result<Vec<f64>, SafetyFault> {
    let qd_v = DVector::from_column_slice(qd);
    if qd_v.amax() <= f64::EPSILON {
        return Ok(q.to_vec());
    }
    let c =
        max_brake_rate(spec, m_mat, h_bias, &qd_v).ok_or(SafetyFault::unreachable(21, [0.0; 3]))?;
    if !c.is_finite() || c <= 0.0 {
        return Err(SafetyFault::unreachable(21, [0.0; 3]));
    }
    let half_t = 0.5 / c.min(most_rate);
    Ok((0..spec.dof).map(|j| q[j] + qd[j] * half_t).collect())
}

/// Joint position/velocity limits along the tick and the stopping segment. A joint already beyond
/// a limit (soft-constraint penetration) may move back but never further out.
fn joint_limit_violation(
    spec: &RobotSpec,
    q: &[f64],
    qd: &[f64],
    q_next: &[f64],
    qd_next: &[f64],
    q_stop: &[f64],
) -> Option<SafetyFault> {
    let outside = |j: usize, v: f64| (spec.q_min[j] - v).max(v - spec.q_max[j]).max(0.0);
    for j in 0..spec.dof {
        let now = outside(j, q[j]);
        for v in [q_next[j], q_stop[j]] {
            if outside(j, v) > now {
                return Some(SafetyFault::unreachable(22, [j as f32, v as f32, 0.0]));
            }
        }
        if qd_next[j].abs() > spec.max_joint_vel_rad_s[j] && qd_next[j].abs() > qd[j].abs() {
            return Some(SafetyFault::unreachable(
                23,
                [j as f32, qd_next[j] as f32, 0.0],
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::LinkCapsule;

    fn dummy_spec(dof: usize, lims: Vec<f64>) -> RobotSpec {
        RobotSpec {
            name: "test_arm".into(),
            dof,
            control_dt_s: 0.001,
            q_min: vec![-3.0; dof],
            q_max: vec![3.0; dof],
            torque_limits_nm: lims,
            max_joint_vel_rad_s: vec![2.5; dof],
            gripper_min_width_m: 0.0,
            gripper_max_width_m: 0.08,
            gripper_finger_length_m: 0.05,
            gripper_tip_overhang_m: 0.01,
            gripper_finger_half_thick_m: 0.005,
            gripper_palm_radius_m: 0.03,
            wrist_length_m: 0.1,
            palm_half_width_m: 0.04,
            link_capsules: vec![LinkCapsule::default()],
            joint_sweep_radius_m: vec![0.8; dof],
            joint_ee_radius_m: vec![0.8; dof],
            workspace_min_m: [0.0, -0.5, 0.0],
            workspace_max_m: [0.8, 0.5, 0.6],
        }
    }

    #[test]
    fn a_gentle_stop_is_planned_longer_than_a_hard_one() {
        let spec = dummy_spec(1, vec![20.0]);
        let m = DMatrix::from_element(1, 1, 1.0);
        let h = DVector::zeros(1);
        let stop = |rate| stopping_config(&spec, &m, &h, &[0.0], &[1.0], rate).expect("stops")[0];
        assert!((stop(f64::INFINITY) - 0.5 / 20.0).abs() < 1e-9);
        assert!((stop(5.0) - 0.1).abs() < 1e-9);
        assert!(
            (stop(500.0) - 0.5 / 20.0).abs() < 1e-9,
            "never faster than the motors"
        );
    }

    #[test]
    fn max_brake_rate_respects_torque_limits_with_gravity_both_signs() {
        let spec = dummy_spec(2, vec![20.0, 15.0]);
        let m = DMatrix::from_row_slice(2, 2, &[2.0, 0.4, 0.4, 1.5]);
        // Test every combination of gravity bias sign and motion direction.
        for h0 in [-12.0, 0.0, 12.0] {
            for h1 in [-8.0, 0.0, 8.0] {
                let h = DVector::from_vec(vec![h0, h1]);
                for v0 in [-1.5, 1.5] {
                    for v1 in [-1.2, 1.2] {
                        let qd = DVector::from_vec(vec![v0, v1]);
                        let c = max_brake_rate(&spec, &m, &h, &qd).expect("finite brake rate");
                        assert!(c > 0.0);
                        let tau = &h - &m * &qd * c;
                        let mut saturated = false;
                        for k in 0..2 {
                            assert!(
                                tau[k].abs() <= spec.torque_limits_nm[k] + 1e-9,
                                "joint {k} exceeded torque limit: |{}| > {} (h={h:?}, qd={qd:?})",
                                tau[k],
                                spec.torque_limits_nm[k]
                            );
                            if (spec.torque_limits_nm[k] - tau[k].abs()).abs() < 1e-6 {
                                saturated = true;
                            }
                        }
                        assert!(
                            saturated,
                            "max_brake_rate must be tight against at least one limit"
                        );
                    }
                }
            }
        }
    }
}
