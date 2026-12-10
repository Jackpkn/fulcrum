pub mod flip;
pub mod pick;
pub mod place;
pub mod rearrange;
pub mod stack;

use crate::backend::{RobotBackend, copy_slice_to_fixed};
use crate::blocker::BlockerAnalyzer;
use crate::fabric::GeometricFabricController;
use crate::observer::{ContactReflex, MomentumObserver};
use crate::planner::{GlobalPlanner, rotation_error_vec};
use crate::swept::{HeldVolume, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_shm::ShmBus;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{
    ControllerMode, KernelConfig, ObjectKey, RobotTelemetry, SafetyFault,
};
use nalgebra::{Matrix3, Rotation3, Unit, Vector3};

/// Mutable runtime context shared across all physical manipulation skills.
pub struct SkillContext<'a> {
    pub cfg: &'a KernelConfig,
    pub mem: &'a mut WorldMemory,
    pub planner: &'a mut GlobalPlanner,
    pub verifier: &'a mut SweptVerifier,
    pub observer: &'a mut MomentumObserver,
    pub shm: Option<&'a ShmBus>,
    pub held: Option<HeldVolume>,
    pub peak_force_n: f32,
    pub min_clearance_m: f32,
    pub cloud_scratch: &'a mut PointCloudSoA,
}

impl<'a> SkillContext<'a> {
    pub fn top_down_rot() -> Matrix3<f64> {
        Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
    }

    pub fn publish_telemetry(
        &self,
        backend: &dyn RobotBackend,
        mode: ControllerMode,
        f_ext: Vector3<f64>,
        fault: SafetyFault,
    ) {
        let Some(bus) = self.shm else { return };
        let st = backend.state();
        let fk = backend.forward_kinematics(&st.q);
        let q_rot = nalgebra::UnitQuaternion::from_matrix(&fk.ee_rot);
        let telem = RobotTelemetry {
            timestamp_ns: st.timestamp_ns,
            mode: mode as u32,
            dof: backend.spec().dof as u32,
            q: copy_slice_to_fixed(&st.q),
            qdot: copy_slice_to_fixed(&st.qdot),
            ee_pos: [fk.ee_pos.x as f32, fk.ee_pos.y as f32, fk.ee_pos.z as f32],
            ee_quat: [q_rot.w as f32, q_rot.i as f32, q_rot.j as f32, q_rot.k as f32],
            jaw_width_m: st.jaw_width_m as f32,
            ext_force_world: [f_ext.x as f32, f_ext.y as f32, f_ext.z as f32],
            estimated_payload_n: (-f_ext.z).max(0.0) as f32,
            held_object: self.held.map(|h| h.key).unwrap_or(ObjectKey::EMPTY),
            active_fault: fault,
        };
        bus.publish_telemetry(&telem);
    }

    /// Engage immediate 1 ms gravity-compensated `SafeHold` on any physical fault.
    pub fn enter_safe_hold(&mut self, backend: &mut dyn RobotBackend, fault: SafetyFault) {
        let q_hold = backend.state().q;
        let jaw = backend.state().jaw_width_m;
        for _ in 0..25 {
            let st = backend.state();
            let (_, h) = backend.dynamics(&st.q, &st.qdot);
            let tau = GeometricFabricController::safe_hold_torque(
                &self.cfg.robot,
                &h,
                &q_hold,
                &st.q,
                &st.qdot,
            );
            backend.step_torque(&tau, jaw);
        }
        self.publish_telemetry(backend, ControllerMode::SafeHold, Vector3::zeros(), fault);
    }

    /// Plan a provably collision-free path to `(target_pos, target_rot)` with automatic
    /// `BlockedBy` attribution if no collision-free corridor exists.
    pub fn plan_verified_to_pose(
        &mut self,
        backend: &dyn RobotBackend,
        target_pos: Vector3<f64>,
        target_rot: Matrix3<f64>,
        subject: ObjectKey,
        excluded: &[ObjectKey],
    ) -> Result<(Vec<Vec<f64>>, f32), SafetyFault> {
        let q_start = backend.state().q;
        let q_goal = self.planner.solve_target_config(
            backend,
            &q_start,
            target_pos,
            target_rot,
            self.cfg.spatial.safety_clearance_m as f64 * 0.5,
            0.06,
        )?;
        match self.planner.plan_path(
            backend,
            self.mem,
            self.verifier,
            &self.cfg.motion,
            &q_start,
            &q_goal,
            excluded,
            self.held,
        ) {
            Ok(path) => {
                let clear =
                    self.verifier
                        .verify_path(backend, self.mem, &path, excluded, self.held)?;
                self.min_clearance_m = self.min_clearance_m.min(clear);
                Ok((path, clear))
            }
            Err(fault) => {
                if !subject.is_empty() {
                    if let Some(diag) = BlockerAnalyzer::diagnose(
                        backend,
                        self.mem,
                        self.planner,
                        self.verifier,
                        &self.cfg.motion,
                        &q_start,
                        &q_goal,
                        subject,
                        self.held,
                    ) {
                        return Err(SafetyFault::blocked_by(
                            subject,
                            diag.blocker,
                            diag.unlocked_clearance_m,
                            diag.suggested_park_xyz,
                        ));
                    }
                }
                Err(fault)
            }
        }
    }

    /// Execute a verified C-space path using the 1 kHz G3F controller with MIHC reflexes
    /// and live System 2 disturbance re-tracking on `live_track_key`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_verified_path(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        gripper_width_m: f64,
        excluded: &[ObjectKey],
        live_track_key: Option<(ObjectKey, Vector3<f64>)>,
        expect_touchdown: bool,
        force_limit_n: f64,
        max_steps_per_wp: usize,
    ) -> Result<ContactReflex, SafetyFault> {
        let dt = self.cfg.robot.control_dt_s;
        let holding = self.held.is_some();
        let wp_pos_tol = (self.cfg.spatial.safety_clearance_m as f64 * 0.8).max(0.008);
        let final_pos_tol = (self.cfg.spatial.ccd_sweep_step_m as f64).clamp(0.0025, 0.004);
        self.observer.reset();

        for (wp_idx, q_wp) in path.iter().enumerate().skip(1) {
            let fk_cur_start = backend.forward_kinematics(&backend.state().q);
            let fk_wp = backend.forward_kinematics(q_wp);
            let mut tgt_pos = fk_wp.ee_pos;
            let tgt_rot = fk_wp.ee_rot;
            let is_last = wp_idx + 1 == path.len();
            let pos_tol = if is_last { final_pos_tol } else { wp_pos_tol };
            let seg_dist = (tgt_pos - fk_cur_start.ee_pos).norm();
            let dyn_steps =
                ((seg_dist / self.cfg.motion.fabric_max_speed_m_s.max(0.05)) * 2.5 / dt) as usize
                    + 500;
            let step_budget = max_steps_per_wp.max(dyn_steps);

            for step in 0..step_budget {
                // Live System 2 perception tick every 16 ms (~60 Hz) during transit:
                // if a human moved the target object, smoothly bend the 1 kHz attractor with ZERO VLM call!
                if step % 16 == 0 {
                    if let Some(h) = self.held {
                        let fk_cur = backend.forward_kinematics(&backend.state().q);
                        let off_local = Vector3::new(
                            h.offset_ee_local[0] as f64,
                            h.offset_ee_local[1] as f64,
                            h.offset_ee_local[2] as f64,
                        );
                        let obj_center = fk_cur.ee_pos + fk_cur.ee_rot * off_local;
                        if let Some(hslot) = self.mem.objects.get_mut(h.key) {
                            hslot.pos_world = [
                                obj_center.x as f32,
                                obj_center.y as f32,
                                obj_center.z as f32,
                            ];
                        }
                    }
                    backend.perceive_into_memory(self.mem, self.cloud_scratch);
                    if let Some((track_key, offset)) = live_track_key {
                        if is_last {
                            let now_ns = backend.state().timestamp_ns;
                            let slot = self.mem.objects.require_tracked(
                                track_key,
                                now_ns,
                                self.cfg.spatial.tracking_max_age_ns,
                            )?;
                            tgt_pos = Vector3::new(
                                slot.pos_world[0] as f64 + offset.x,
                                slot.pos_world[1] as f64 + offset.y,
                                slot.pos_world[2] as f64 + offset.z,
                            );
                        }
                    }
                    if let Some(bus) = self.shm {
                        self.mem.publish_to_shm(bus);
                    }
                }

                let st = backend.state();
                let fk = backend.forward_kinematics(&st.q);
                let (m_mat, h_bias) = backend.dynamics(&st.q, &st.qdot);
                let tau = GeometricFabricController::compute_torque(
                    &self.cfg.robot,
                    &self.cfg.motion,
                    &fk,
                    &m_mat,
                    &h_bias,
                    &st.q,
                    &st.qdot,
                    tgt_pos,
                    tgt_rot,
                    Some(q_wp),
                    self.mem,
                    excluded,
                );
                backend.step_torque(&tau, gripper_width_m);

                let st_next = backend.state();
                let f_ext = self
                    .observer
                    .update(&m_mat, &h_bias, &fk.jac_p, &st_next.qdot, &tau, dt);
                self.peak_force_n = self.peak_force_n.max(f_ext.norm() as f32);

                if step % 8 == 0 {
                    self.publish_telemetry(
                        backend,
                        ControllerMode::Executing,
                        f_ext,
                        SafetyFault::NONE,
                    );
                }

                match self.observer.evaluate_reflex(
                    f_ext,
                    st.jaw_width_m,
                    holding,
                    expect_touchdown,
                    force_limit_n,
                    &self.cfg.safety,
                ) {
                    Ok(ContactReflex::Touchdown) => return Ok(ContactReflex::Touchdown),
                    Ok(ContactReflex::None) => {}
                    Err(fault) => {
                        self.enter_safe_hold(backend, fault);
                        return Err(fault);
                    }
                }

                let pos_err = (tgt_pos - fk.ee_pos).norm();
                let rot_err = rotation_error_vec(&(tgt_rot * fk.ee_rot.transpose())).norm();
                if pos_err <= pos_tol && rot_err <= 0.12 {
                    break;
                }
            }
        }
        Ok(ContactReflex::None)
    }
}

/// Construct a rotation matrix rotating `base_rot` by `angle_rad` around unit `axis_world`.
pub fn rotate_around_axis(
    base_rot: Matrix3<f64>,
    axis_world: Vector3<f64>,
    angle_rad: f64,
) -> Matrix3<f64> {
    let unit = Unit::new_normalize(if axis_world.norm() > 1e-6 {
        axis_world
    } else {
        Vector3::x()
    });
    let delta = Rotation3::from_axis_angle(&unit, angle_rad);
    delta.matrix() * base_rot
}
