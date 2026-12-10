pub mod advance;
pub mod carry;
pub mod flip;
pub mod pick;
pub mod place;
pub mod pour;
pub mod pull;
pub mod push;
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
    CommandTrace, ControllerMode, KernelConfig, MAX_TRACE_STAGES, ObjectKey, RobotTelemetry,
    SafetyFault, StageTiming,
};
use nalgebra::{Matrix3, Rotation3, Unit, Vector3};
use std::time::Instant;

/// Lightweight per-command timing & jitter collector (zero allocation on hot path after reserve).
#[derive(Default)]
pub struct TraceRecorder {
    pub plan_us: u64,
    pub blocker_diag_us: u64,
    pub exec_wall_us: u64,
    pub sim_start_ns: u64,
    pub tick_us_samples: Vec<u32>,
    pub stages: Vec<StageTiming>,
}

impl TraceRecorder {
    pub fn with_capacity(sim_start_ns: u64) -> Self {
        Self {
            plan_us: 0,
            blocker_diag_us: 0,
            exec_wall_us: 0,
            sim_start_ns,
            tick_us_samples: Vec::with_capacity(4096),
            stages: Vec::with_capacity(MAX_TRACE_STAGES),
        }
    }

    pub fn push_stage(&mut self, name: &str, wall_us: u64, sim_ms: u64) {
        if self.stages.len() < MAX_TRACE_STAGES {
            self.stages.push(StageTiming::new(
                name,
                wall_us.min(u32::MAX as u64) as u32,
                sim_ms.min(u32::MAX as u64) as u32,
            ));
        }
    }

    pub fn finalize(
        &mut self,
        cmd_id: u64,
        op: u32,
        ok: bool,
        auto_cleared: bool,
        dof: u8,
        total_wall_us: u64,
        sim_end_ns: u64,
        ccd_checks: u32,
        peak_force_n: f32,
        min_clearance_m: f32,
        fault: SafetyFault,
        fault_link_name: &str,
    ) -> CommandTrace {
        let mut tr = CommandTrace {
            cmd_id,
            total_wall_us,
            plan_us: self.plan_us,
            blocker_diag_us: self.blocker_diag_us,
            exec_wall_us: self.exec_wall_us,
            op,
            fault_kind: fault.kind as u32,
            fault_capsule_idx: fault.link_or_code,
            sim_time_ms: (sim_end_ns.saturating_sub(self.sim_start_ns) / 1_000_000) as u32,
            ccd_checks,
            tick_count: self.tick_us_samples.len() as u32,
            peak_force_n,
            min_clearance_m,
            ok: u8::from(ok),
            auto_cleared_blocker: u8::from(auto_cleared),
            dof,
            stage_count: self.stages.len().min(MAX_TRACE_STAGES) as u8,
            ..Default::default()
        };
        tr.set_fault_link_name(fault_link_name);
        if !self.tick_us_samples.is_empty() {
            let sum: u64 = self.tick_us_samples.iter().map(|&x| x as u64).sum();
            tr.tick_avg_us = (sum / self.tick_us_samples.len() as u64) as u32;
            self.tick_us_samples.sort_unstable();
            let p99_idx = ((self.tick_us_samples.len() as f64) * 0.99) as usize;
            tr.tick_p99_us =
                self.tick_us_samples[p99_idx.min(self.tick_us_samples.len() - 1)];
            tr.tick_max_us = *self.tick_us_samples.last().unwrap_or(&0);
        }
        for (i, s) in self.stages.iter().take(MAX_TRACE_STAGES).enumerate() {
            tr.stages[i] = *s;
        }
        tr
    }
}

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
    pub trace: TraceRecorder,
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

    /// Close or open the gripper while holding arm posture, exiting early once jaws settle.
    pub fn settle_gripper(
        &mut self,
        backend: &mut dyn RobotBackend,
        target_width_m: f64,
        min_steps: usize,
        max_steps: usize,
        publish_mem: bool,
    ) {
        let q_hold = backend.state().q;
        let mut prev_w = backend.state().jaw_width_m;
        let mut stable_ticks = 0usize;
        for step in 0..max_steps {
            let (st, _, _, h) = backend.live_kin_and_dyn();
            let tau = GeometricFabricController::safe_hold_torque(
                &self.cfg.robot,
                &h,
                &q_hold,
                &st.q,
                &st.qdot,
            );
            backend.step_torque(&tau, target_width_m);
            if step % 16 == 0 {
                if publish_mem {
                    backend.perceive_into_memory(self.mem, self.cloud_scratch);
                    if let Some(bus) = self.shm {
                        self.mem.publish_to_shm(bus);
                    }
                }
                self.publish_telemetry(
                    backend,
                    ControllerMode::Executing,
                    Vector3::zeros(),
                    SafetyFault::NONE,
                );
            }
            let cur_w = backend.state().jaw_width_m;
            if (cur_w - prev_w).abs() < 4e-5 {
                stable_ticks += 1;
            } else {
                stable_ticks = 0;
            }
            prev_w = cur_w;
            if step + 1 >= min_steps && stable_ticks >= 20 {
                break;
            }
        }
    }

    /// Engage immediate 1 ms gravity-compensated `SafeHold` on any physical fault.
    pub fn enter_safe_hold(&mut self, backend: &mut dyn RobotBackend, fault: SafetyFault) {
        let q_hold = backend.state().q;
        let jaw = backend.state().jaw_width_m;
        for _ in 0..25 {
            let (st, _, _, h) = backend.live_kin_and_dyn();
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
        let t_plan = Instant::now();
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
                self.trace.plan_us += t_plan.elapsed().as_micros() as u64;
                Ok((path, clear))
            }
            Err(fault) => {
                self.trace.plan_us += t_plan.elapsed().as_micros() as u64;
                if !subject.is_empty() {
                    let t_blk = Instant::now();
                    let diag = BlockerAnalyzer::diagnose(
                        backend,
                        self.mem,
                        self.planner,
                        self.verifier,
                        &self.cfg.motion,
                        &q_start,
                        &q_goal,
                        subject,
                        self.held,
                    );
                    self.trace.blocker_diag_us += t_blk.elapsed().as_micros() as u64;
                    if let Some(diag) = diag {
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

    /// Execute a verified C-space path using the 1 kHz G3F controller with smooth waypoint blending,
    /// fast live `M(q)/h(q,qdot)` reads, MIHC reflexes, and live System 2 disturbance tracking.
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
        self.execute_verified_path_at_speed(
            backend,
            path,
            gripper_width_m,
            excluded,
            live_track_key,
            expect_touchdown,
            force_limit_n,
            max_steps_per_wp,
            None,
        )
    }

    /// Same as `execute_verified_path`, with an optional speed cap for low-impulse contact skills
    /// (e.g., compliant pushing or articulated pulling).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_verified_path_at_speed(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        gripper_width_m: f64,
        excluded: &[ObjectKey],
        live_track_key: Option<(ObjectKey, Vector3<f64>)>,
        expect_touchdown: bool,
        force_limit_n: f64,
        max_steps_per_wp: usize,
        max_speed_m_s: Option<f64>,
    ) -> Result<ContactReflex, SafetyFault> {
        let mut motion_cfg = self.cfg.motion;
        if let Some(v_cap) = max_speed_m_s {
            motion_cfg.fabric_max_speed_m_s = motion_cfg.fabric_max_speed_m_s.min(v_cap);
        }
        let dt = self.cfg.robot.control_dt_s;
        let holding = self.held.is_some();
        // Smooth lookahead blend radius on intermediate RRT waypoints (avoids stop-and-go braking).
        let blend_pos_tol = (self.cfg.spatial.safety_clearance_m as f64 * 2.5).max(0.022);
        let final_pos_tol = (self.cfg.spatial.ccd_sweep_step_m as f64).clamp(0.0025, 0.0045);
        self.observer.reset();

        for (wp_idx, q_wp) in path.iter().enumerate().skip(1) {
            let fk_cur_start = backend.forward_kinematics(&backend.state().q);
            let fk_wp = backend.forward_kinematics(q_wp);
            let mut tgt_pos = fk_wp.ee_pos;
            let tgt_rot = fk_wp.ee_rot;
            let is_last = wp_idx + 1 == path.len();
            let pos_tol = if is_last { final_pos_tol } else { blend_pos_tol };
            let rot_tol = if is_last { 0.12 } else { 0.25 };
            let seg_dist = (tgt_pos - fk_cur_start.ee_pos).norm();
            let dyn_steps =
                ((seg_dist / motion_cfg.fabric_max_speed_m_s.max(0.05)) * 2.2 / dt) as usize + 450;
            let step_budget = max_steps_per_wp.max(dyn_steps);

            let mut tracked_vel = Vector3::zeros();
            for step in 0..step_budget {
                // Adaptive live System 2 perception cadence: 62.5 Hz when intercepting a moving
                // target (`|v| > 1.5 cm/s`), 15.6 Hz during normal static transit.
                let moving_target = live_track_key.is_some() && tracked_vel.norm() > 0.015;
                let perceive_stride = if moving_target { 16 } else { 64 };
                if step % perceive_stride == 0 {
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
                            let base_pos = Vector3::new(
                                slot.pos_world[0] as f64 + offset.x,
                                slot.pos_world[1] as f64 + offset.y,
                                slot.pos_world[2] as f64 + offset.z,
                            );
                            let vel = Vector3::new(
                                slot.vel_world[0] as f64,
                                slot.vel_world[1] as f64,
                                slot.vel_world[2] as f64,
                            );
                            tracked_vel = vel;
                            if vel.norm() > 0.015 {
                                let cur_ee = backend.forward_kinematics(&backend.state().q).ee_pos;
                                let lead_s = ((base_pos - cur_ee).norm()
                                    / motion_cfg.fabric_max_speed_m_s.max(0.25))
                                    .clamp(0.0, 0.25);
                                let mut shift = vel * lead_s;
                                // Cap predictive lead displacement & keep strictly above table clearance.
                                if shift.norm() > 0.14 {
                                    shift = shift.normalize() * 0.14;
                                }
                                let min_z = self.mem.esdf.table_z().unwrap_or(0.0) as f64
                                    + self.cfg.robot.gripper_tip_overhang_m
                                    + self.cfg.spatial.safety_clearance_m as f64;
                                let pred = base_pos + shift;
                                tgt_pos = Vector3::new(pred.x, pred.y, pred.z.max(min_z));
                            } else {
                                tgt_pos = base_pos;
                            }
                        }
                    }
                    if let Some(bus) = self.shm {
                        self.mem.publish_to_shm(bus);
                    }
                } else if moving_target && is_last {
                    // Smooth 1 kHz dead-reckoning between perception ticks for zero staircase lag.
                    tgt_pos += tracked_vel * dt;
                }

                // Measure pure 1 kHz control tick (zero-reset live state + FK + dynamics + G3F torque).
                let tick_t0 = Instant::now();
                let (st, fk, m_mat, h_bias) = backend.live_kin_and_dyn();
                let tau = GeometricFabricController::compute_torque(
                    &self.cfg.robot,
                    &motion_cfg,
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
                let compute_us = tick_t0.elapsed().as_micros() as u32;
                self.trace.tick_us_samples.push(compute_us);
                self.trace.exec_wall_us += compute_us as u64;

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
                if pos_err <= pos_tol && rot_err <= rot_tol {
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
