//! 1 kHz Sensorless Generalized-Momentum External Force Observer (MIHC).
//! Detects touchdown, jam, unexpected contact, and payload slip with zero F/T sensor.

use crate::motor_belief::MotorBelief;
use fulcrum_types::{FaultKind, SafetyConfig, SafetyFault};
use nalgebra::{DMatrix, DVector, Vector3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactReflex {
    None,
    Touchdown,
    /// Motion intended to make contact stopped converging while the observer measured a contact
    /// force: the environment (pushed object, drawer end stop, seated part) limits further travel.
    ContactLimited,
}

pub struct MomentumObserver {
    dof: usize,
    ko_gain: f64,
    r_hat: DVector<f64>,
    integral: DVector<f64>,
    initialized: bool,
    nominal_payload_n: f64,
    /// Kept over resets: the motors stay the same.
    pub motors: MotorBelief,
}

impl MomentumObserver {
    pub fn new(dof: usize, safety: &SafetyConfig) -> Self {
        Self {
            dof,
            ko_gain: 2.0 * std::f64::consts::PI * safety.observer_gain_hz.max(5.0),
            r_hat: DVector::zeros(dof),
            integral: DVector::zeros(dof),
            initialized: false,
            nominal_payload_n: 0.0,
            motors: MotorBelief::new(dof),
        }
    }

    pub fn reset(&mut self) {
        self.r_hat.fill(0.0);
        self.integral.fill(0.0);
        self.initialized = false;
        self.nominal_payload_n = 0.0;
    }

    /// Joint torque that the model does not explain (N m).
    pub fn residual(&self) -> &[f64] {
        self.r_hat.as_slice()
    }

    pub fn latch_payload(&mut self, payload_n: f64) {
        self.nominal_payload_n = payload_n.max(0.0);
    }

    /// Seed from the pre-command sample so the first impulse is observable.
    pub(crate) fn prime(&mut self, mass: &DMatrix<f64>, velocity: &[f64]) {
        if !self.initialized {
            self.integral = mass * DVector::from_column_slice(velocity);
            self.initialized = true;
        }
    }

    /// Projection through the wrist Jacobian can hide a proximal disturbance.
    /// Actuator ratings are an outer sanity bound, not human contact limits.
    pub(crate) fn check_residual(&self, limits_nm: &[f64]) -> Result<(), SafetyFault> {
        if limits_nm.len() != self.dof
            || self
                .r_hat
                .iter()
                .zip(limits_nm)
                .any(|(r, l)| !r.is_finite() || !l.is_finite() || *l <= 0. || r.abs() > *l)
        {
            return Err(SafetyFault::simple(FaultKind::EmergencyStop));
        }
        Ok(())
    }

    /// Update external torque residual `r_hat` without differentiating noisy accelerations,
    /// and map to 3D world-frame external force at the end-effector via damped Jacobian transpose.
    pub fn update(
        &mut self,
        m_mat: &DMatrix<f64>,
        h_bias: &DVector<f64>,
        jac_p: &DMatrix<f64>,
        qdot: &[f64],
        tau_cmd: &[f64],
        dt: f64,
    ) -> Vector3<f64> {
        let qd = DVector::from_column_slice(qdot);
        let tau = DVector::from_column_slice(tau_cmd);
        let p_mom = m_mat * &qd;

        if !self.initialized {
            self.integral = p_mom.clone();
            self.r_hat.fill(0.0);
            self.initialized = true;
            return Vector3::zeros();
        }

        // Generalized momentum residual: r = K_O * (p - int(tau - h + r) dt)
        let p_dot_model = &tau - h_bias + &self.r_hat;
        self.integral += p_dot_model * dt;
        self.r_hat = (&p_mom - &self.integral) * self.ko_gain;

        // Project joint torque residual -> Cartesian external force F_ext via (J J^T + eps I)^-1 J r
        let jjt = jac_p * jac_p.transpose() + DMatrix::<f64>::identity(3, 3) * 1e-3;
        if let Some(inv) = jjt.try_inverse() {
            let f = inv * (jac_p * &self.r_hat);
            Vector3::new(f[0], f[1], f[2])
        } else {
            Vector3::repeat(f64::NAN)
        }
    }

    /// Evaluate strict fail-fast force & slip reflexes.
    pub fn evaluate_reflex(
        &self,
        f_ext: Vector3<f64>,
        jaw_width_m: f64,
        empty_jaw_m: Option<f64>,
        expect_touchdown: bool,
        force_limit_n: f64,
        safety: &SafetyConfig,
    ) -> Result<ContactReflex, SafetyFault> {
        let f_mag = f_ext.norm();
        if !f_mag.is_finite()
            || !jaw_width_m.is_finite()
            || !force_limit_n.is_finite()
            || force_limit_n <= 0.
        {
            return Err(SafetyFault::simple(FaultKind::EmergencyStop));
        }
        if f_mag > force_limit_n {
            let axis = if f_mag > 1e-6 {
                let u = f_ext / f_mag;
                [u.x as f32, u.y as f32, u.z as f32]
            } else {
                [0.0; 3]
            };
            return Err(SafetyFault::force_limit(
                f_mag as f32,
                force_limit_n as f32,
                axis,
            ));
        }
        if let Some(empty_jaw_m) = empty_jaw_m {
            if jaw_width_m <= empty_jaw_m.max(safety.slip_jaw_collapse_m) {
                return Err(SafetyFault::slip_detected(jaw_width_m as f32, 0.0));
            }
            if self.nominal_payload_n > 0.4 {
                let current_payload = (-f_ext.z).max(0.0);
                let drop = self.nominal_payload_n - current_payload;
                if drop > self.nominal_payload_n * safety.slip_payload_drop_ratio {
                    return Err(SafetyFault::slip_detected(jaw_width_m as f32, drop as f32));
                }
            }
        }
        if expect_touchdown && f_ext.z >= safety.touchdown_force_n {
            return Ok(ContactReflex::Touchdown);
        }
        Ok(ContactReflex::None)
    }
}

#[cfg(test)]
mod tests;
