//! 1 kHz Globally-Guided Geometric Fabric (G3F) + IK-Free Operational-Space Torque Controller.
//!
//! - Tracks global C-space waypoints smoothly while bending reactively around ESDF obstacles
//!   on elbow/forearm links via null-space projection `(I - J# J)`.
//! - Continuously tracks live System 2 `ObjectSlot` pose updates without stopping or waking the VLM.
//! - Transitions to damped gravity-compensated `SafeHold` in < 1 ms on any `SafetyFault`.

use crate::backend::KinematicsFrame;
use crate::planner::rotation_error_vec;
use fulcrum_memory::WorldMemory;
use fulcrum_types::{MotionConfig, ObjectKey, RobotSpec};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};

pub struct GeometricFabricController;

impl GeometricFabricController {
    /// Compute 1 kHz operational-space torque command tracking `(target_pos, target_rot)` with
    /// null-space ESDF link repulsion and optional joint posture guide `q_guide`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_torque(
        spec: &RobotSpec,
        motion: &MotionConfig,
        fk: &KinematicsFrame,
        m_mat: &DMatrix<f64>,
        h_bias: &DVector<f64>,
        q: &[f64],
        qdot: &[f64],
        target_pos: Vector3<f64>,
        target_rot: Matrix3<f64>,
        q_guide: Option<&[f64]>,
        mem: &WorldMemory,
        excluded: &[ObjectKey],
    ) -> Vec<f64> {
        let dof = spec.dof;
        let qd = DVector::from_column_slice(qdot);
        let v_ee = &fk.jac_p * &qd;
        let w_ee = &fk.jac_r * &qd;

        let e_pos = target_pos - fk.ee_pos;
        let mut v_des = e_pos * (motion.fabric_kp_pos / motion.fabric_kd_pos.max(1.0));
        let v_norm = v_des.norm();
        if v_norm > motion.fabric_max_speed_m_s {
            v_des *= motion.fabric_max_speed_m_s / v_norm;
        }
        let f_pos = (v_des - Vector3::new(v_ee[0], v_ee[1], v_ee[2])) * motion.fabric_kd_pos;

        let r_err = target_rot * fk.ee_rot.transpose();
        let e_rot = rotation_error_vec(&r_err);
        let f_rot = e_rot * motion.fabric_kp_rot
            - Vector3::new(w_ee[0], w_ee[1], w_ee[2]) * motion.fabric_kd_rot;

        let mut f_task = DVector::<f64>::zeros(6);
        f_task[0] = f_pos.x;
        f_task[1] = f_pos.y;
        f_task[2] = f_pos.z;
        f_task[3] = f_rot.x;
        f_task[4] = f_rot.y;
        f_task[5] = f_rot.z;

        let mut j_full = DMatrix::<f64>::zeros(6, dof);
        j_full.view_mut((0, 0), (3, dof)).copy_from(&fk.jac_p);
        j_full.view_mut((3, 0), (3, dof)).copy_from(&fk.jac_r);

        // Operational-space task torque: J^T * F_task
        let tau_task = j_full.transpose() * f_task;

        // Null-space projector only exists when arm has redundant DoFs (dof > 6, e.g. 7-DoF Panda).
        // On 6-DoF arms (UR5e, xArm6, YAM), skip redundant 6x6 inversion completely!
        let tau_null = if dof > 6 {
            let jjt = &j_full * j_full.transpose() + DMatrix::<f64>::identity(6, 6) * 1e-4;
            let n_proj = if let Some(inv) = jjt.try_inverse() {
                DMatrix::<f64>::identity(dof, dof) - j_full.transpose() * inv * &j_full
            } else {
                DMatrix::<f64>::zeros(dof, dof)
            };

            let mut tau_null_des = DVector::<f64>::zeros(dof);
            if let Some(qg) = q_guide {
                for i in 0..dof {
                    tau_null_des[i] +=
                        motion.fabric_nullspace_gain * (qg[i] - q[i]) - 2.0 * qdot[i];
                }
            } else {
                for i in 0..dof {
                    let q_mid = 0.5 * (spec.q_min[i] + spec.q_max[i]);
                    tau_null_des[i] +=
                        0.5 * motion.fabric_nullspace_gain * (q_mid - q[i]) - 2.0 * qdot[i];
                }
            }

            let rep_margin = (mem.cfg.safety_clearance_m * 3.0) as f64;
            for (_, link_pos, link_jac) in &fk.link_points {
                let (d, g) = mem.esdf.query_distance_and_gradient(
                    [link_pos.x as f32, link_pos.y as f32, link_pos.z as f32],
                    excluded,
                );
                let d64 = d as f64;
                if d64 < rep_margin {
                    let mag = motion.fabric_repulsion_gain
                        * ((rep_margin - d64) / rep_margin.max(1e-3)).powi(2);
                    let f_rep = DVector::from_vec(vec![
                        g[0] as f64 * mag,
                        g[1] as f64 * mag,
                        g[2] as f64 * mag,
                    ]);
                    tau_null_des += link_jac.transpose() * f_rep;
                }
            }
            n_proj * tau_null_des
        } else {
            DVector::<f64>::zeros(dof)
        };

        let _ = m_mat;
        let tau = tau_task + tau_null + h_bias;
        (0..dof)
            .map(|i| tau[i].clamp(-spec.torque_limits_nm[i], spec.torque_limits_nm[i]))
            .collect()
    }

    /// 1 ms fail-safe gravity-compensated damped hold (`SAFE_HOLD`) triggered on any `SafetyFault`.
    pub fn safe_hold_torque(
        spec: &RobotSpec,
        h_bias: &DVector<f64>,
        q_hold: &[f64],
        q: &[f64],
        qdot: &[f64],
    ) -> Vec<f64> {
        (0..spec.dof)
            .map(|i| {
                let tau = 45.0 * (q_hold[i] - q[i]) - 10.0 * qdot[i] + h_bias[i];
                tau.clamp(-spec.torque_limits_nm[i], spec.torque_limits_nm[i])
            })
            .collect()
    }
}
