//! A robot whose surroundings are changed by a "human" at a chosen control tick.

use fulcrum_control::{ArmState, KinematicsFrame, RobotBackend};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::MujocoBackend;
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use fulcrum_types::RobotSpec;
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};

struct Disturbance {
    at_tick: u64,
    to: [f64; 3],
}

pub struct DisturbedBackend {
    pub inner: MujocoBackend,
    thing: &'static str,
    pub ticks: u64,
    pending: Option<Disturbance>,
    pub fired_at: Option<u64>,
    /// Height of the thing just before.
    pub height_m: f32,
    /// Width the hand was told to hold when the disturbance came.
    grip_m: f64,
    /// First tick after it at which the hand was told to open: the robot has noticed and stopped.
    pub let_go_at: Option<u64>,
    /// Largest force (N) on anything that was not held between the fingers, the table left out.
    pub pressed_n: f64,
}

impl DisturbedBackend {
    pub fn new(inner: MujocoBackend, thing: &'static str) -> Self {
        Self {
            inner,
            thing,
            ticks: 0,
            pending: None,
            fired_at: None,
            height_m: 0.0,
            grip_m: 0.0,
            let_go_at: None,
            pressed_n: 0.0,
        }
    }

    pub fn schedule(&mut self, at_tick: u64, to: [f64; 3]) {
        self.pending = Some(Disturbance {
            at_tick: self.ticks + at_tick,
            to,
        });
    }
}

impl RobotBackend for DisturbedBackend {
    fn spec(&self) -> &RobotSpec {
        self.inner.spec()
    }
    fn state(&self) -> ArmState {
        self.inner.state()
    }
    fn forward_kinematics(&self, q: &[f64]) -> KinematicsFrame {
        self.inner.forward_kinematics(q)
    }
    fn forward_kinematics_capsules(
        &self,
        q: &[f64],
        out: &mut CapsuleSetSoA,
    ) -> (Vector3<f64>, Matrix3<f64>) {
        self.inner.forward_kinematics_capsules(q, out)
    }
    fn dynamics(&self, q: &[f64], qdot: &[f64]) -> (DMatrix<f64>, DVector<f64>) {
        self.inner.dynamics(q, qdot)
    }
    fn live_kin_and_dyn(&self) -> (ArmState, KinematicsFrame, DMatrix<f64>, DVector<f64>) {
        self.inner.live_kin_and_dyn()
    }
    fn step_torque(&mut self, tau_nm: &[f64], gripper_width_m: f64) {
        self.ticks += 1;
        if self
            .pending
            .as_ref()
            .is_some_and(|d| self.ticks >= d.at_tick)
        {
            let d = self.pending.take().expect("checked above");
            self.height_m = super::body_center(&self.inner, self.thing)[2];
            self.inner
                .simulate_human_nudge(self.thing, d.to)
                .expect("nudge");
            self.fired_at = Some(self.ticks);
            self.grip_m = gripper_width_m;
        }
        if self.fired_at.is_some()
            && self.let_go_at.is_none()
            && gripper_width_m > self.grip_m + 0.01
        {
            self.let_go_at = Some(self.ticks);
        }
        self.inner.step_torque(tau_nm, gripper_width_m);
        self.pressed_n = self.pressed_n.max(self.inner.push_force().0);
    }
    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud: &mut PointCloudSoA) {
        self.inner.perceive_into_memory(mem, cloud);
    }
}
