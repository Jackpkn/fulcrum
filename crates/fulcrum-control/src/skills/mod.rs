pub mod advance;
pub mod carry;
pub mod closing;
mod closing_room;
pub mod contact_program;
pub mod executor;
pub mod feel;
pub mod flip;
pub mod free_place;
pub mod grasp_choice;
pub mod hanging;
pub mod insert;
pub mod inspect;
pub mod look_again;
mod pace;
pub mod pick;
pub mod pick_program;
pub mod place;
pub mod place_program;
pub mod plate_scoop;
pub mod pour;
pub mod program;
pub mod pull;
pub mod push;
pub mod rearrange;
pub mod stack;
mod stand_by;
pub mod surface_grasp;
pub mod touching;
pub mod unscrew;

use crate::backend::{RobotBackend, copy_slice_to_fixed};
use crate::fabric::GeometricFabricController;
use crate::observer::MomentumObserver;
use crate::planner::GlobalPlanner;
use crate::swept::{HeldVolume, ObstacleScope, SweptVerifier, TouchZone};
use fulcrum_memory::WorldMemory;
use fulcrum_shm::ShmBus;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{
    CommandTrace, ControllerMode, KernelConfig, MAX_TRACE_STAGES, ObjectKey, RobotTelemetry,
    SafetyFault, StageTiming,
};
use nalgebra::{Matrix3, Rotation3, Unit, Vector3};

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

    #[allow(clippy::too_many_arguments)]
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
            tr.tick_p99_us = self.tick_us_samples[p99_idx.min(self.tick_us_samples.len() - 1)];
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
    /// Command being executed; motions abort with `Cancelled` when a client cancels it.
    pub cmd_id: u64,
    pub held: Option<HeldVolume>,
    /// Object being pushed, so its hidden parts are not mistaken for foreign obstacles.
    pub pushed: Option<crate::push_dynamics::PushedObject>,
    /// Set while the hand works where it cannot avoid touching: motions are then slow and gentle.
    pub touch: Option<TouchZone>,
    /// How much further the thing in the hand may hang down than was seen (m).
    pub hangs_m: f64,
    /// Grasps of this command that ran into something.
    pub felt: Vec<touching::Felt>,
    pub peak_force_n: f32,
    pub min_clearance_m: f32,
    pub cloud_scratch: &'a mut PointCloudSoA,
    pub trace: TraceRecorder,
}

impl<'a> SkillContext<'a> {
    /// What a motion may touch now.
    pub(crate) fn scope<'k>(&self, contact: &'k [ObjectKey]) -> ObstacleScope<'k> {
        ObstacleScope {
            touch: self.touch,
            ..ObstacleScope::contact(contact)
        }
    }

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
            ee_quat: [
                q_rot.w as f32,
                q_rot.i as f32,
                q_rot.j as f32,
                q_rot.k as f32,
            ],
            jaw_width_m: st.jaw_width_m as f32,
            ext_force_world: [f_ext.x as f32, f_ext.y as f32, f_ext.z as f32],
            estimated_payload_n: (-f_ext.z).max(0.0) as f32,
            held_object: self.held.map(|h| h.key).unwrap_or(ObjectKey::EMPTY),
            active_fault: fault,
        };
        bus.publish_telemetry(&telem);
    }

    /// Ask the motors for what makes `tau` arrive at the joints; returns what was asked for.
    pub(crate) fn drive(
        &self,
        backend: &mut dyn RobotBackend,
        tau: &[f64],
        qdot: &[f64],
        jaw_m: f64,
    ) -> Vec<f64> {
        let limits = &self.cfg.robot.torque_limits_nm;
        let sent = self.observer.motors.command(tau, qdot, limits);
        backend.step_torque(&sent, jaw_m);
        sent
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
        self.settle_gripper_at(
            backend,
            &q_hold,
            target_width_m,
            min_steps,
            max_steps,
            publish_mem,
        );
    }

    /// `settle_gripper` with the arm held at `q_hold`, wherever it is now.
    pub(crate) fn settle_gripper_at(
        &mut self,
        backend: &mut dyn RobotBackend,
        q_hold: &[f64],
        target_width_m: f64,
        min_steps: usize,
        max_steps: usize,
        publish_mem: bool,
    ) {
        let mut rest = closing::JawRest::at(backend.state().jaw_width_m);
        for step in 0..max_steps {
            let (st, _, _, h) = backend.live_kin_and_dyn();
            let tau = GeometricFabricController::safe_hold_torque(
                &self.cfg.robot,
                &h,
                q_hold,
                &st.q,
                &st.qdot,
            );
            self.drive(backend, &tau, &st.qdot, target_width_m);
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
            let at_rest = rest.reached(backend.state().jaw_width_m);
            if step + 1 >= min_steps && at_rest {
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
            self.drive(backend, &tau, &st.qdot, jaw);
        }
        self.publish_telemetry(backend, ControllerMode::SafeHold, Vector3::zeros(), fault);
    }

    /// Back straight up (jaws open) far enough that the fingers clear anything they were touching,
    /// so perception sees the workspace unoccluded and a fresh plan can start from free space.
    pub fn retreat_up(
        &mut self,
        backend: &mut dyn RobotBackend,
        contact: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        let q_start = backend.state().q;
        let fk = backend.forward_kinematics(&q_start);
        let base_lift = self.cfg.robot.gripper_finger_length_m
            + 4.0 * self.cfg.spatial.safety_clearance_m as f64;
        let table_z = self.mem.esdf.table_z().unwrap_or(0.0) as f64;
        let min_clear_z = table_z + 2.0 * self.cfg.robot.wrist_length_m.max(0.105);
        let open_w = self.cfg.robot.gripper_max_width_m;
        let goal_z = (fk.ee_pos.z + base_lift).max(min_clear_z);
        let lift = (goal_z - fk.ee_pos.z).max(base_lift);
        let goal = Vector3::new(fk.ee_pos.x, fk.ee_pos.y, fk.ee_pos.z + lift);
        if let Ok((path, _)) =
            self.plan_verified_to_pose(backend, goal, fk.ee_rot, ObjectKey::EMPTY, contact)
        {
            if self
                .execute_verified_path(
                    backend,
                    &path,
                    open_w,
                    contact,
                    None,
                    false,
                    self.cfg.safety.default_force_limit_n,
                )
                .is_ok()
            {
                return Ok(());
            }
        }
        // Fallback for tight halo intrusion: chain fine pure-vertical DLS steps (`null_gain = 0`)
        // from the current live state so joint-space chord bowing never dips closer while lifting.
        let q_start = backend.state().q;
        let fk = backend.forward_kinematics(&q_start);
        let steps = 5usize;
        let mut q_prev = q_start.clone();
        let mut chain = Vec::with_capacity(steps + 1);
        chain.push(q_start);
        for s in 1..=steps {
            let sub = fk.ee_pos + Vector3::new(0.0, 0.0, lift * (s as f64 / steps as f64));
            let q_next = self
                .planner
                .solve_minimal_motion_config(backend, &q_prev, sub, fk.ee_rot)?;
            q_prev = q_next.clone();
            chain.push(q_next);
        }
        let scope = self.scope(contact);
        self.verifier
            .verify_path(backend, self.mem, &chain, scope, self.held)?;
        self.execute_verified_path(
            backend,
            &chain,
            open_w,
            contact,
            None,
            false,
            self.cfg.safety.default_force_limit_n,
        )
        .map(|_| ())
    }

    /// Open the jaws and forget the payload (failed lift plan, slip, snatch). Its pose stays
    /// unconfirmed until perception re-acquires it, so a retry re-grasps where it really is.
    pub fn abandon_payload(&mut self, backend: &mut dyn RobotBackend) {
        let Some(held) = self.held.take() else { return };
        self.mem
            .objects
            .set_held(held.key, false, backend.state().timestamp_ns);
        self.let_go(backend, self.cfg.robot.gripper_max_width_m, &[held.key]);
        let table_z = self.mem.esdf.table_z().unwrap_or(0.0);
        let slots = self.mem.objects.active_slots_mut();
        fulcrum_memory::falling::let_fall(slots, held.key, table_z);
    }

    /// Attribute unowned measured voxels inside the attached payload volume to the payload, and
    /// those inside a pushed object's predicted volume to that object.
    pub fn claim_payload_voxels(&mut self, backend: &dyn RobotBackend) {
        if let Some(pushed) = self.pushed {
            let ee = backend.forward_kinematics(&backend.state().q).ee_pos;
            let (a, b, r) = pushed.segment([ee.x, ee.y]);
            self.mem
                .esdf
                .claim_unowned_within_capsule(a, b, r, pushed.key);
        }
        let Some(h) = self.held else { return };
        let fk = backend.forward_kinematics(&backend.state().q);
        let off = Vector3::new(
            h.offset_ee_local[0] as f64,
            h.offset_ee_local[1] as f64,
            h.offset_ee_local[2] as f64,
        );
        let center = fk.ee_pos + fk.ee_rot * off;
        let axis = fk.ee_rot * Vector3::new(0.0, 0.0, (h.half_z_m - h.radius_m).max(0.0) as f64);
        let (pa, pb) = (center - axis, center + axis);
        // What was hidden when it was gripped comes into view now that it hangs free.
        let down = Vector3::new(0.0, 0.0, self.hangs_m);
        let (pa, pb) = if pa.z < pb.z {
            (pa - down, pb)
        } else {
            (pa, pb - down)
        };
        self.mem.esdf.claim_unowned_within_capsule(
            [pa.x as f32, pa.y as f32, pa.z as f32],
            [pb.x as f32, pb.y as f32, pb.z as f32],
            h.radius_m,
            h.key,
        );
    }

    /// Remember where the held thing is believed to be when the hand opens: seeing it there tells how far the
    /// cameras are off.
    pub(crate) fn note_release(&mut self, backend: &dyn RobotBackend) {
        self.sync_held_slot_pose(backend);
        let st = backend.state();
        let yaw = closing::hand_yaw(&backend.forward_kinematics(&st.q).ee_rot);
        if let Some(slot) = self.held.and_then(|h| self.mem.objects.get(h.key)) {
            let at = [slot.pos_world[0], slot.pos_world[1]].map(f64::from);
            self.mem
                .eye_bias
                .released(slot.key, yaw, at, st.timestamp_ns);
        }
    }

    /// Sync the held object's world position and orientation from live robot FK before perception.
    pub fn sync_held_slot_pose(&mut self, backend: &dyn RobotBackend) {
        let Some(h) = self.held else { return };
        let fk = backend.forward_kinematics(&backend.state().q);
        let off = Vector3::new(
            h.offset_ee_local[0] as f64,
            h.offset_ee_local[1] as f64,
            h.offset_ee_local[2] as f64,
        );
        let center = fk.ee_pos + fk.ee_rot * off;
        let q_ee = nalgebra::UnitQuaternion::from_matrix(&fk.ee_rot);
        let q_rel = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
            h.quat_ee_local[0] as f64,
            h.quat_ee_local[1] as f64,
            h.quat_ee_local[2] as f64,
            h.quat_ee_local[3] as f64,
        ));
        let q_w = q_ee * q_rel;
        if let Some(hslot) = self.mem.objects.get_mut(h.key) {
            hslot.pos_world = [center.x as f32, center.y as f32, center.z as f32];
            hslot.quat_world = [q_w.w as f32, q_w.i as f32, q_w.j as f32, q_w.k as f32];
        }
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
