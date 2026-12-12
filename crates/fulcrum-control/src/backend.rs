//! Hardware-agnostic `RobotBackend` trait (Dependency Inversion).
//! MuJoCo C-API, real Franka FCI, SO-101, or analytical test arms implement this single trait.

use fulcrum_memory::WorldMemory;
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use fulcrum_types::{MAX_DOF, RobotSpec};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};

/// Instantaneous proprioceptive snapshot from hardware encoders or physics engine.
#[derive(Clone, Debug)]
pub struct ArmState {
    pub timestamp_ns: u64,
    pub q: Vec<f64>,
    pub qdot: Vec<f64>,
    pub jaw_width_m: f64,
}

/// Pure forward-kinematics frame at arbitrary joint configuration `q`.
#[derive(Clone, Debug)]
pub struct KinematicsFrame {
    pub ee_pos: Vector3<f64>,
    pub ee_rot: Matrix3<f64>,
    /// Linear Jacobian `3 x dof`.
    pub jac_p: DMatrix<f64>,
    /// Angular Jacobian `3 x dof`.
    pub jac_r: DMatrix<f64>,
    /// World-frame link collision capsules derived from `RobotSpec` geometry.
    pub link_capsules: CapsuleSetSoA,
    /// Link world positions `(link_idx, pos, 3xdof_jac)` for null-space obstacle repulsion.
    pub link_points: Vec<(u32, Vector3<f64>, DMatrix<f64>)>,
}

/// Abstract hardware / simulator driver consumed by `ManipulationKernel`.
pub trait RobotBackend {
    fn spec(&self) -> &RobotSpec;
    fn state(&self) -> ArmState;
    fn forward_kinematics(&self, q: &[f64]) -> KinematicsFrame;
    /// Fast kinematics-only collision capsule evaluation (skips Jacobians & dynamics for 10x faster CCD).
    fn forward_kinematics_capsules(
        &self,
        q: &[f64],
        out: &mut CapsuleSetSoA,
    ) -> (Vector3<f64>, Matrix3<f64>) {
        let fk = self.forward_kinematics(q);
        out.clear();
        for i in 0..fk.link_capsules.len() {
            out.push_tagged(
                [
                    fk.link_capsules.ax[i],
                    fk.link_capsules.ay[i],
                    fk.link_capsules.az[i],
                ],
                [
                    fk.link_capsules.bx[i],
                    fk.link_capsules.by[i],
                    fk.link_capsules.bz[i],
                ],
                fk.link_capsules.rad[i],
                fk.link_capsules.group[i],
                fk.link_capsules.is_finger[i] != 0,
            );
        }
        (fk.ee_pos, fk.ee_rot)
    }
    /// Nominal rigid-body inertia matrix `M(q)` (`dof x dof`) and gravity/Coriolis bias `h(q, qdot)`.
    fn dynamics(&self, q: &[f64], qdot: &[f64]) -> (DMatrix<f64>, DVector<f64>);
    /// Fast zero-copy read of current `(state, fk, M, h)` directly from the live simulator step.
    fn live_kin_and_dyn(&self) -> (ArmState, KinematicsFrame, DMatrix<f64>, DVector<f64>) {
        let st = self.state();
        let fk = self.forward_kinematics(&st.q);
        let (m, h) = self.dynamics(&st.q, &st.qdot);
        (st, fk, m, h)
    }
    /// Send 1 kHz joint torque command (Nm) and desired gripper opening (m).
    fn step_torque(&mut self, tau_nm: &[f64], gripper_width_m: f64);
    /// Sample current 3D foreground cloud + clusters from calibrated depth sensors into `WorldMemory`.
    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud_scratch: &mut PointCloudSoA);
}

#[inline]
pub fn copy_slice_to_fixed(src: &[f64]) -> [f32; MAX_DOF] {
    let mut out = [0.0f32; MAX_DOF];
    for (dst, &val) in out.iter_mut().zip(src.iter()) {
        *dst = val as f32;
    }
    out
}
