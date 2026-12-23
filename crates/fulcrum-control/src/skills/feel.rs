//! Motion by touch: the hand presses down with a chosen force while it follows a sideways path.
//!
//! Position control stops a few millimetres from its goal and builds up force when something is in the way.
//! Here the force is the command and the height is what comes out, so a tip can glide over a surface and drop
//! into an opening narrower than the arm can aim at. All torques still pass the safety shield.

use crate::backend::RobotBackend;
use crate::fabric::GeometricFabricController;
use crate::shield::{SafetyShield, ShieldAction};
use crate::skills::SkillContext;
use crate::skills::executor::{fresh_step, shield_stop_complete, valid_feedback};
use crate::swept::ObstacleScope;
use fulcrum_types::{ControllerMode, FaultKind, ObjectKey, SafetyFault};
use nalgebra::{DVector, Matrix3, Vector3};

const LOOK_EVERY: u64 = 128;
const TELL_EVERY: u64 = 8;
const RAMP_S: f64 = 1.5;
/// Sideways the hand is this many times stiffer than in free motion, or friction would hold the tip back.
const SIDE_GAIN: f64 = 3.0;
/// Extra damping on the way down (N s/m): when something gives way suddenly the hand must not run into its end.
const SINK_DAMPING: f64 = 200.0;

/// One motion by touch.
pub struct Feel<'k> {
    pub rot: Matrix3<f64>,
    /// Force at the start and at the end; it grows evenly over `RAMP_S`, so nothing is hit at speed.
    pub press_n: [f64; 2],
    pub jaw: f64,
    /// What the hand and the thing in it may touch.
    pub contact: &'k [ObjectKey],
    pub longest_s: f64,
}

impl Feel<'_> {
    fn press_at(&self, t: f64) -> f64 {
        let [from, to] = self.press_n;
        from + (to - from) * (t / RAMP_S).min(1.0)
    }
}

impl SkillContext<'_> {
    /// Press down and follow `path(seconds)` (horizontal hand position) until `stop(seconds, hand)` says so.
    /// Returns whether it did before the time was over.
    pub fn feel(
        &mut self,
        backend: &mut dyn RobotBackend,
        how: &Feel<'_>,
        path: impl Fn(f64) -> [f64; 2],
        mut stop: impl FnMut(f64, Vector3<f64>) -> bool,
    ) -> Result<bool, SafetyFault> {
        let dt = self.cfg.robot.control_dt_s;
        let scope = ObstacleScope::contact(how.contact);
        self.observer.reset();
        let mut shield = SafetyShield::arm(self.mem, scope, self.held, &*backend, self.verifier);
        for tick in 0..(how.longest_s / dt) as u64 {
            if self.shm.is_some_and(|b| b.is_cancelled(self.cmd_id)) {
                return self.halt(backend, SafetyFault::simple(FaultKind::Cancelled));
            }
            if tick % LOOK_EVERY == 0 {
                self.sync_held_slot_pose(&*backend);
                backend.perceive_into_memory(self.mem, self.cloud_scratch);
                self.claim_payload_voxels(&*backend);
                shield.refresh(self.mem, scope, self.held);
            }
            let t = tick as f64 * dt;
            let (hand, force) =
                self.feel_tick(backend, how, (path(t), how.press_at(t)), &mut shield)?;
            if tick % TELL_EVERY == 0 {
                let mode = ControllerMode::Executing;
                self.publish_telemetry(backend, mode, force, SafetyFault::NONE);
            }
            if stop(t, hand) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn halt<T>(
        &mut self,
        backend: &mut dyn RobotBackend,
        fault: SafetyFault,
    ) -> Result<T, SafetyFault> {
        self.enter_safe_hold(backend, fault);
        Err(fault)
    }

    /// One control step; returns the hand position and the measured outside force.
    fn feel_tick(
        &mut self,
        backend: &mut dyn RobotBackend,
        how: &Feel<'_>,
        (aim, press_n): ([f64; 2], f64),
        shield: &mut SafetyShield,
    ) -> Result<(Vector3<f64>, Vector3<f64>), SafetyFault> {
        let robot = &self.cfg.robot;
        let (st, fk, m, h) = backend.live_kin_and_dyn();
        if !valid_feedback(&st, robot.dof) {
            return Err(SafetyFault::simple(FaultKind::EmergencyStop));
        }
        self.observer.prime(&m, &st.qdot);
        // The controller turns this height error into the wanted force.
        let qdot = DVector::from_column_slice(&st.qdot);
        let falling = -(fk.jac_p.row(2) * qdot)[0];
        let sink = (press_n - SINK_DAMPING * falling) / self.cfg.motion.fabric_kp_pos;
        let hand = fk.ee_pos;
        let table_z = f64::from(self.mem.esdf.table_z().unwrap_or(0.0));
        let lowest = table_z + robot.gripper_tip_overhang_m;
        let target = Vector3::new(
            hand.x + SIDE_GAIN * (aim[0] - hand.x),
            hand.y + SIDE_GAIN * (aim[1] - hand.y),
            (hand.z - sink).max(lowest),
        );
        let wanted = GeometricFabricController::compute_torque(
            robot,
            &self.cfg.motion,
            &fk,
            &m,
            &h,
            &st.q,
            &st.qdot,
            target,
            how.rot,
            None,
            self.mem,
            how.contact,
        );
        let (tau, action) = shield.filter(
            &*backend,
            self.verifier,
            &self.cfg.spatial,
            &st,
            &m,
            &h,
            &wanted,
            self.held,
        );
        // The shield's braking torque is applied until the arm can stop within one step.
        if let ShieldAction::Brake(fault) = action
            && shield_stop_complete(robot, &m, &h, &st.qdot)
        {
            return self.halt(backend, fault);
        }
        if !tau.iter().all(|v| v.is_finite()) {
            return Err(SafetyFault::simple(FaultKind::EmergencyStop));
        }
        self.drive(backend, &tau, &st.qdot, how.jaw);
        let after = backend.state();
        let dt = robot.control_dt_s;
        if !valid_feedback(&after, robot.dof)
            || !fresh_step(st.timestamp_ns, after.timestamp_ns, dt)
        {
            return Err(SafetyFault::simple(FaultKind::EmergencyStop));
        }
        let force = self
            .observer
            .update(&m, &h, &fk.jac_p, &after.qdot, &tau, dt);
        self.peak_force_n = self.peak_force_n.max(force.norm() as f32);
        let reflex = self.observer.evaluate_reflex(
            force,
            st.jaw_width_m,
            self.held.map(|h| h.empty_jaw_m),
            false,
            self.cfg.safety.default_force_limit_n,
            &self.cfg.safety,
        );
        let bad = self
            .observer
            .check_residual(&robot.torque_limits_nm)
            .err()
            .or(reflex.err());
        match bad {
            Some(fault) => self.halt(backend, fault),
            None => Ok((fk.ee_pos, force)),
        }
    }
}

/// An outward spiral whose turns lie `pitch` apart, run at a steady speed.
pub fn spiral(pitch: f64, speed: f64, t: f64) -> [f64; 2] {
    // Length along the spiral is about pi r^2 / pitch.
    let r = (pitch * speed * t / std::f64::consts::PI).sqrt();
    let a = std::f64::consts::TAU * r / pitch;
    [r * a.cos(), r * a.sin()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spiral_passes_near_every_place() {
        let tried: Vec<[f64; 2]> = (0..11_000)
            .map(|i| spiral(0.001, 0.015, f64::from(i) * 1e-3))
            .collect();
        for i in 0..200 {
            let r = 0.006 * (f64::from(i) / 200.0).sqrt();
            let a = 0.7 * f64::from(i);
            let near = tried
                .iter()
                .map(|t| (t[0] - r * a.cos()).hypot(t[1] - r * a.sin()))
                .fold(f64::MAX, f64::min);
            assert!(near < 0.0008, "{r} {a}: {near}");
        }
    }

    #[test]
    fn the_spiral_keeps_its_speed() {
        for t in [2.0, 5.0, 9.0] {
            let (a, b) = (spiral(0.001, 0.015, t), spiral(0.001, 0.015, t + 0.001));
            let v = (a[0] - b[0]).hypot(a[1] - b[1]) / 0.001;
            assert!((v - 0.015).abs() < 0.003, "{v}");
        }
    }
}
