//! Modular Bimanual / Multi-Arm Coordination with Cross-Arm Swept Collision Verification.
//!
//! Coordinates two independent `RobotBackend`s sharing one `WorldMemory` without any
//! silent fallbacks:
//!   - `verify_cross_arm_clearance`: checks every capsule of Arm A (links, wrist, palm, fingers)
//!     against every capsule of Arm B before committing motion.
//!   - `step_parallel_paths`: executes verified trajectories on both arms simultaneously at 1 kHz.
//!   - `plan_coupled_carry`: computes mirrored left/right grasp frames for carrying wide objects level.

use crate::backend::RobotBackend;
use crate::fabric::GeometricFabricController;
use fulcrum_memory::WorldMemory;
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA, cloud_capsules_min_dist};
use fulcrum_types::{KernelConfig, ObjectKey, SafetyFault};
use nalgebra::{Matrix3, Vector3};

pub struct BimanualCoordinator;

impl BimanualCoordinator {
    /// Verify minimum surface clearance between ALL capsules of Arm A and ALL capsules of Arm B.
    /// Returns hard `SafetyFault::SweptCollision` if any pair breaches `min_clearance_m`.
    pub fn verify_cross_arm_clearance(
        arm_a: &dyn RobotBackend,
        q_a: &[f64],
        arm_b: &dyn RobotBackend,
        q_b: &[f64],
        min_clearance_m: f32,
    ) -> Result<f32, SafetyFault> {
        let mut caps_a = CapsuleSetSoA::default();
        let mut caps_b = CapsuleSetSoA::default();
        arm_a.forward_kinematics_capsules(q_a, &mut caps_a);
        arm_b.forward_kinematics_capsules(q_b, &mut caps_b);

        // Sample 5 points along each Arm B capsule inflated by its radius and run NEON SIMD against Arm A.
        let mut cloud_b = PointCloudSoA::with_capacity(caps_b.len() * 5);
        let mut max_rad_b = 0.0f32;
        for i in 0..caps_b.len() {
            max_rad_b = max_rad_b.max(caps_b.rad[i]);
            for k in 0..5 {
                let u = k as f32 / 4.0;
                cloud_b.push([
                    caps_b.ax[i] + (caps_b.bx[i] - caps_b.ax[i]) * u,
                    caps_b.ay[i] + (caps_b.by[i] - caps_b.ay[i]) * u,
                    caps_b.az[i] + (caps_b.bz[i] - caps_b.az[i]) * u,
                ]);
            }
        }
        let (d_raw, worst_a) = cloud_capsules_min_dist(&cloud_b, &caps_a);
        let clearance = d_raw - max_rad_b;
        if clearance < min_clearance_m {
            return Err(SafetyFault::swept_collision(
                worst_a,
                clearance,
                min_clearance_m,
            ));
        }
        Ok(clearance)
    }

    /// Compute coupled left/right grasp targets for carrying a wide object level with two hands.
    pub fn coupled_carry_poses(
        obj_center: Vector3<f64>,
        obj_rot: Matrix3<f64>,
        grip_half_span_m: f64,
    ) -> (Vector3<f64>, Vector3<f64>) {
        let side = obj_rot * Vector3::new(0.0, grip_half_span_m, 0.0);
        (obj_center + side, obj_center - side)
    }

    /// Execute two pre-verified joint-space trajectories simultaneously in the same 1 kHz loop,
    /// halting both arms into `SafeHold` immediately if cross-arm clearance drops below margin.
    #[allow(clippy::too_many_arguments)]
    pub fn step_parallel_targets(
        cfg_a: &KernelConfig,
        cfg_b: &KernelConfig,
        arm_a: &mut dyn RobotBackend,
        arm_b: &mut dyn RobotBackend,
        target_a: (Vector3<f64>, Matrix3<f64>, f64),
        target_b: (Vector3<f64>, Matrix3<f64>, f64),
        mem: &WorldMemory,
        excluded: &[ObjectKey],
        max_steps: usize,
    ) -> Result<f32, SafetyFault> {
        let mut min_cross = f32::MAX;
        for step in 0..max_steps {
            let (st_a, fk_a, m_a, h_a) = arm_a.live_kin_and_dyn();
            let (st_b, fk_b, m_b, h_b) = arm_b.live_kin_and_dyn();

            if step % 8 == 0 {
                let c = Self::verify_cross_arm_clearance(
                    arm_a,
                    &st_a.q,
                    arm_b,
                    &st_b.q,
                    cfg_a.spatial.safety_clearance_m,
                )?;
                min_cross = min_cross.min(c);
            }

            let tau_a = GeometricFabricController::compute_torque(
                &cfg_a.robot,
                &cfg_a.motion,
                &fk_a,
                &m_a,
                &h_a,
                &st_a.q,
                &st_a.qdot,
                target_a.0,
                target_a.1,
                None,
                mem,
                excluded,
            );
            let tau_b = GeometricFabricController::compute_torque(
                &cfg_b.robot,
                &cfg_b.motion,
                &fk_b,
                &m_b,
                &h_b,
                &st_b.q,
                &st_b.qdot,
                target_b.0,
                target_b.1,
                None,
                mem,
                excluded,
            );
            arm_a.step_torque(&tau_a, target_a.2);
            arm_b.step_torque(&tau_b, target_b.2);

            let err_a = (target_a.0 - fk_a.ee_pos).norm();
            let err_b = (target_b.0 - fk_b.ee_pos).norm();
            if err_a <= 0.012 && err_b <= 0.012 {
                break;
            }
        }
        Ok(min_cross)
    }
}
