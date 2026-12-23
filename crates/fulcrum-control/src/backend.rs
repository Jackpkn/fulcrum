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
    /// Optional receiver sensor. Samples must be comparable over one pour.
    fn receiver_quantity(&self, _center: [f32; 3], _half_extents: [f32; 3]) -> Option<f64> {
        None
    }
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
    /// Active wrist-camera inspection: same pipeline as `perceive_into_memory`, but forces any
    /// calibrated eye-in-hand depth camera into the fusion and `VisibilityGrid` carve.
    fn perceive_inspect(&self, mem: &mut WorldMemory, cloud_scratch: &mut PointCloudSoA) {
        self.perceive_into_memory(mem, cloud_scratch);
    }
}

#[inline]
pub fn copy_slice_to_fixed(src: &[f64]) -> [f32; MAX_DOF] {
    let mut out = [0.0f32; MAX_DOF];
    for (dst, &val) in out.iter_mut().zip(src.iter()) {
        *dst = val as f32;
    }
    out
}

/// Damped-least-squares inverse kinematics to an end-effector pose, seeded at `q_seed` and clamped to the
/// joint limits. Returns `(q, position_error_m, rotation_error_rad)` of the best iterate.
pub fn solve_pose_ik(
    backend: &dyn RobotBackend,
    q_seed: &[f64],
    target_pos: &Vector3<f64>,
    target_rot: &Matrix3<f64>,
    max_iters: usize,
) -> (Vec<f64>, f64, f64) {
    const DAMPING: f64 = 0.045;
    const POS_TOL_M: f64 = 0.002;
    const ROT_TOL_RAD: f64 = 0.03;
    let spec = backend.spec();
    let mut q = q_seed.to_vec();
    let (mut ep, mut er) = (f64::MAX, f64::MAX);
    for iter in 0..=max_iters {
        let fk = backend.forward_kinematics(&q);
        let e_pos = target_pos - fk.ee_pos;
        let e_rot = nalgebra::Rotation3::from_matrix_unchecked(target_rot * fk.ee_rot.transpose())
            .scaled_axis();
        (ep, er) = (e_pos.norm(), e_rot.norm());
        if (ep < POS_TOL_M && er < ROT_TOL_RAD) || iter == max_iters {
            break;
        }
        let mut jac = DMatrix::<f64>::zeros(6, q.len());
        jac.view_mut((0, 0), (3, q.len())).copy_from(&fk.jac_p);
        jac.view_mut((3, 0), (3, q.len())).copy_from(&fk.jac_r);
        let rhs = DVector::from_iterator(6, e_pos.iter().chain(e_rot.iter()).copied());
        let jjt = &jac * jac.transpose() + DMatrix::<f64>::identity(6, 6) * (DAMPING * DAMPING);
        let Some(step) = jjt.lu().solve(&rhs) else {
            break;
        };
        let dq = jac.transpose() * step;
        for (j, qj) in q.iter_mut().enumerate() {
            *qj = (*qj + dq[j]).clamp(spec.q_min[j], spec.q_max[j]);
        }
    }
    (q, ep, er)
}

/// One sample of a joint-space path with its end-effector pose.
pub struct PostureSample {
    pub q: Vec<f64>,
    pub ee_pos: Vector3<f64>,
    pub ee_rot: Matrix3<f64>,
}

/// Joint-space path out of a bad posture (e.g. a wrist pinned at its joint limit, where Cartesian
/// control cannot escape) into the IK solution for `target` seeded from the nominal posture `q_nominal`.
/// Min-jerk in joint space, at most `max_dq_per_step` rad per joint per sample; each sample carries its
/// forward-kinematics pose so a Cartesian controller can track it. `None` if the target has no IK solution.
pub fn plan_reposture(
    backend: &dyn RobotBackend,
    q_now: &[f64],
    q_nominal: &[f64],
    target_pos: &Vector3<f64>,
    target_rot: &Matrix3<f64>,
    max_dq_per_step: f64,
) -> Option<Vec<PostureSample>> {
    const IK_ITERS: usize = 200;
    const POS_TOL_M: f64 = 0.002;
    const ROT_TOL_RAD: f64 = 0.03;
    let (q_goal, ep, er) = solve_pose_ik(backend, q_nominal, target_pos, target_rot, IK_ITERS);
    if ep > POS_TOL_M || er > ROT_TOL_RAD || max_dq_per_step <= 0.0 {
        return None;
    }
    let span = q_goal
        .iter()
        .zip(q_now)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0, f64::max);
    // Min-jerk peak speed is 1.875x the mean, so size the sample count for the peak.
    let n = ((1.875 * span / max_dq_per_step).ceil() as usize).max(1);
    Some(
        (1..=n)
            .map(|k| {
                let (s, _) = crate::motion::quintic_min_jerk(k as f64 / n as f64);
                let q: Vec<f64> = q_now
                    .iter()
                    .zip(&q_goal)
                    .map(|(c, g)| c + (g - c) * s)
                    .collect();
                let fk = backend.forward_kinematics(&q);
                PostureSample {
                    q,
                    ee_pos: fk.ee_pos,
                    ee_rot: fk.ee_rot,
                }
            })
            .collect(),
    )
}
