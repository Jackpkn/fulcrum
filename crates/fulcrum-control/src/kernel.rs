//! Top-level 1 kHz ManipulationKernel dispatching zero-copy `CommandPacket` -> `CommandReceipt`.

use crate::backend::RobotBackend;
use crate::observer::MomentumObserver;
use crate::planner::GlobalPlanner;
use crate::skills::carry::execute_carry;
use crate::skills::flip::execute_flip;
use crate::skills::inspect::execute_inspect_view;
use crate::skills::pick::execute_pick;
use crate::skills::place::execute_place;
use crate::skills::pour::execute_pour;
use crate::skills::pull::execute_pull_articulated;
use crate::skills::push::execute_push;
use crate::skills::rearrange::{park_blocker_aside, run_with_optional_blocker_clear, set_down};
use crate::skills::stack::execute_stack;
use crate::skills::{SkillContext, TraceRecorder};
use crate::skills::{advance::execute_press, insert::execute_insert};
use crate::swept::{HeldVolume, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_shm::ShmBus;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{
    CommandOp, CommandPacket, CommandReceipt, CommandTrace, ControllerMode, DeltaEventKind,
    FaultKind, GraspMode, KernelConfig, MaterialClass, ObjectKey, SafetyFault,
};
use std::time::Instant;

pub struct ManipulationKernel {
    pub cfg: KernelConfig,
    pub mem: WorldMemory,
    pub planner: GlobalPlanner,
    pub verifier: SweptVerifier,
    pub observer: MomentumObserver,
    pub held: Option<HeldVolume>,
    pub last_trace: CommandTrace,
    cloud_scratch: PointCloudSoA,
}

impl ManipulationKernel {
    pub fn new(cfg: KernelConfig, planner_seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let mem = WorldMemory::new(cfg.spatial);
        let observer = MomentumObserver::new(cfg.robot.dof, &cfg.safety);
        Ok(Self {
            cfg,
            mem,
            planner: GlobalPlanner::new(planner_seed),
            verifier: SweptVerifier::new(),
            observer,
            held: None,
            last_trace: CommandTrace::default(),
            cloud_scratch: PointCloudSoA::with_capacity(8192),
        })
    }

    /// Lift the open hand clear of whatever it touches, so the next decision starts in free space.
    /// A held object is kept: letting go is a decision for the caller.
    pub fn retreat(
        &mut self,
        backend: &mut dyn RobotBackend,
        touching: ObjectKey,
    ) -> Result<(), SafetyFault> {
        if self.held.is_some() {
            return Ok(());
        }
        backend.perceive_into_memory(&mut self.mem, &mut self.cloud_scratch);
        self.free_context(backend).retreat_up(backend, &[touching])
    }

    /// Hold still for a moment and take in the new pictures, for example because something expected was not seen.
    pub fn look(&mut self, backend: &mut dyn RobotBackend) {
        self.free_context(backend).look(backend);
    }

    /// Go to `q_rest`, out of the picture, so that everything can be seen. Does nothing with a full hand.
    pub fn step_back(
        &mut self,
        backend: &mut dyn RobotBackend,
        q_rest: &[f64],
        touching: ObjectKey,
    ) -> Result<(), SafetyFault> {
        if self.held.is_some() {
            return Ok(());
        }
        backend.perceive_into_memory(&mut self.mem, &mut self.cloud_scratch);
        self.free_context(backend)
            .step_back(backend, q_rest, &[touching])
    }

    /// Hold the arm at `q_hold` for about `seconds` and keep looking. One place is held all the time: holding
    /// wherever the arm is at every look lets it sink bit by bit.
    pub fn wait_at(&mut self, backend: &mut dyn RobotBackend, q_hold: &[f64], seconds: f64) {
        self.free_context(backend).wait_at(backend, q_hold, seconds);
    }

    /// Set the payload down on a free piece of table near the hand. It is no longer where the task
    /// wants it, but the hand can see, clear blockers and approach afresh.
    pub fn set_down(&mut self, backend: &mut dyn RobotBackend) -> Result<(), SafetyFault> {
        backend.perceive_into_memory(&mut self.mem, &mut self.cloud_scratch);
        let mut ctx = self.free_context(backend);
        let result = set_down(&mut ctx, backend);
        self.held = ctx.held;
        backend.perceive_into_memory(&mut self.mem, &mut self.cloud_scratch);
        result
    }

    /// Context for motions the supervisor makes between commands.
    fn free_context(&mut self, backend: &dyn RobotBackend) -> SkillContext<'_> {
        let sim_start_ns = backend.state().timestamp_ns;
        SkillContext {
            cfg: &self.cfg,
            mem: &mut self.mem,
            planner: &mut self.planner,
            verifier: &mut self.verifier,
            observer: &mut self.observer,
            shm: None,
            cmd_id: 0,
            held: self.held,
            pushed: None,
            touch: None,
            hangs_m: 0.0,
            felt: Vec::new(),
            peak_force_n: 0.0,
            min_clearance_m: f32::MAX,
            cloud_scratch: &mut self.cloud_scratch,
            trace: TraceRecorder::with_capacity(sim_start_ns),
        }
    }

    /// Execute one zero-copy `CommandPacket` synchronously against `backend` and return a strict
    /// `CommandReceipt` (zero silent fallbacks).
    pub fn execute_command(
        &mut self,
        backend: &mut dyn RobotBackend,
        cmd: CommandPacket,
        shm: Option<&ShmBus>,
    ) -> CommandReceipt {
        let t0 = Instant::now();
        let sim_start_ns = backend.state().timestamp_ns;
        if let Some(bus) = shm {
            bus.set_active_cmd(cmd.cmd_id);
        }
        self.verifier.reset_counters();
        // What the wrist camera just revealed keeps its number until it is named.
        let naming_revealed = cmd.op == CommandOp::TagObject as u32
            && self.mem.inspect_anchor.is_some()
            && !self.mem.clusters.is_empty();
        if !naming_revealed {
            backend.perceive_into_memory(&mut self.mem, &mut self.cloud_scratch);
            if let Some(bus) = shm {
                self.mem.publish_to_shm(bus);
            }
        }

        let mut ctx = SkillContext {
            cfg: &self.cfg,
            mem: &mut self.mem,
            planner: &mut self.planner,
            verifier: &mut self.verifier,
            observer: &mut self.observer,
            shm,
            cmd_id: cmd.cmd_id,
            held: self.held,
            pushed: None,
            touch: None,
            hangs_m: 0.0,
            felt: Vec::new(),
            peak_force_n: 0.0,
            min_clearance_m: f32::MAX,
            cloud_scratch: &mut self.cloud_scratch,
            trace: TraceRecorder::with_capacity(sim_start_ns),
        };

        let auto_clear = cmd.allow_auto_clear_blocker != 0;
        let grasp_mode = match cmd.grasp_mode {
            1 => GraspMode::SidePinch,
            2 => GraspMode::RimGrasp,
            3 => GraspMode::HandlePull,
            _ => GraspMode::TopPinch,
        };

        let is_motion =
            cmd.op != CommandOp::TagObject as u32 && cmd.op != CommandOp::EmergencyStop as u32;
        if is_motion && !shm.is_some_and(|b| b.is_cancelled(cmd.cmd_id)) {
            ctx.get_to_know(backend, &[cmd.primary, cmd.secondary]);
        }
        let cancelled_in_queue = shm.is_some_and(|b| b.is_cancelled(cmd.cmd_id));
        let outcome: Result<bool, SafetyFault> = match cmd.op {
            _ if cancelled_in_queue => Err(SafetyFault::simple(FaultKind::Cancelled)),
            x if x == CommandOp::TagObject as u32 => {
                let len = cmd
                    .label
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(cmd.label.len());
                let label = std::str::from_utf8(&cmd.label[..len]).unwrap_or("object");
                let now_ns = backend.state().timestamp_ns;
                let mat = match cmd.grasp_mode {
                    1 => MaterialClass::RigidPlastic,
                    2 => MaterialClass::Wood,
                    3 => MaterialClass::Metal,
                    4 => MaterialClass::Ceramic,
                    5 => MaterialClass::Glass,
                    6 => MaterialClass::SoftDeformable,
                    _ => MaterialClass::Unknown,
                };
                let frag = cmd.fragility as f32 / 255.0;
                let is_cont = cmd.is_container != 0;
                let has_liq = cmd.upright_lock != 0;
                // Open-world cluster tagging: secondary.instance_id holds live unlabeled cluster_id!
                let tagged = if cmd.secondary.instance_id > 0 {
                    ctx.mem.tag_cluster(
                        cmd.secondary.instance_id,
                        label,
                        cmd.primary.instance_id.max(1),
                        mat,
                        frag,
                        is_cont,
                        has_liq,
                        now_ns,
                    )
                } else {
                    let ext = if cmd.target_axis[0] > 0.0 {
                        cmd.target_axis
                    } else {
                        [ctx.cfg.spatial.voxel_size_m * 2.0; 3]
                    };
                    ctx.mem.objects.upsert_object(
                        label,
                        cmd.primary.instance_id.max(1),
                        cmd.target_pos,
                        [1.0, 0.0, 0.0, 0.0],
                        ext,
                        mat,
                        frag,
                        0.35,
                        is_cont,
                        now_ns,
                    )
                };
                tagged.map(|k| {
                    let pos = ctx
                        .mem
                        .objects
                        .get(k)
                        .map(|s| s.pos_world)
                        .unwrap_or(cmd.target_pos);
                    ctx.mem.deltas.push(
                        now_ns,
                        DeltaEventKind::ObjectTagged,
                        k,
                        ObjectKey::EMPTY,
                        pos,
                        cmd.secondary.instance_id as f32,
                        FaultKind::None,
                    );
                    false
                })
            }
            x if x == CommandOp::Pick as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_pick(c, b, cmd.primary, grasp_mode)
                })
            }
            x if x == CommandOp::PlaceAtPose as u32 => {
                execute_place(&mut ctx, backend, cmd.target_pos, &[]).map(|()| false)
            }
            x if x == CommandOp::Stack as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_stack(c, b, cmd.primary, cmd.secondary)
                })
            }
            x if x == CommandOp::Flip as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_flip(c, b, cmd.primary, cmd.target_axis, cmd.angle_rad)
                })
            }
            x if x == CommandOp::Push as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_push(c, b, cmd.primary, cmd.target_pos)
                })
            }
            x if x == CommandOp::Pour as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_pour(c, b, cmd.primary, cmd.secondary, cmd.angle_rad)
                })
            }
            x if x == CommandOp::PullArticulated as u32 => execute_pull_articulated(
                &mut ctx,
                backend,
                cmd.primary,
                cmd.target_axis,
                cmd.angle_rad,
            )
            .map(|()| false),
            x if x == CommandOp::Carry as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_carry(c, b, cmd.primary, cmd.secondary, cmd.target_pos, grasp_mode)
                })
            }
            x if x == CommandOp::Press as u32 => execute_press(
                &mut ctx,
                backend,
                cmd.primary,
                cmd.target_axis,
                cmd.angle_rad,
            )
            .map(|()| false),
            x if x == CommandOp::Insert as u32 => {
                run_with_optional_blocker_clear(&mut ctx, backend, auto_clear, |c, b| {
                    execute_insert(c, b, cmd.primary, cmd.secondary)
                })
            }
            x if x == CommandOp::InspectView as u32 => execute_inspect_view(
                &mut ctx,
                backend,
                cmd.primary,
                cmd.target_pos,
                cmd.angle_rad,
            )
            .map(|()| false),
            x if x == CommandOp::ClearBlocker as u32 => {
                park_blocker_aside(&mut ctx, backend, cmd.primary, cmd.target_pos).map(|()| true)
            }
            x if x == CommandOp::EmergencyStop as u32 => {
                let fault = SafetyFault::simple(FaultKind::EmergencyStop);
                ctx.enter_safe_hold(backend, fault);
                Err(fault)
            }
            _ => Ok(false),
        };

        self.held = ctx.held;
        let peak_force = ctx.peak_force_n;
        let min_clear = if ctx.min_clearance_m.is_finite() && ctx.min_clearance_m < 1e9 {
            ctx.min_clearance_m
        } else {
            0.0
        };

        let total_wall_us = t0.elapsed().as_micros() as u64;
        let sim_end_ns = backend.state().timestamp_ns;
        let ccd_checks = ctx.verifier.ccd_checks;
        let (receipt, trace) = match outcome {
            Ok(cleared) => {
                ctx.publish_telemetry(
                    backend,
                    ControllerMode::Idle,
                    nalgebra::Vector3::zeros(),
                    SafetyFault::NONE,
                );
                let tr = ctx.trace.finalize(
                    cmd.cmd_id,
                    cmd.op,
                    true,
                    cleared,
                    self.cfg.robot.dof as u8,
                    total_wall_us,
                    sim_end_ns,
                    ccd_checks,
                    peak_force,
                    min_clear,
                    SafetyFault::NONE,
                    "",
                );
                (
                    CommandReceipt {
                        cmd_id: cmd.cmd_id,
                        ok: 1,
                        auto_cleared_blocker: u8::from(cleared),
                        _pad: [0; 2],
                        duration_us: total_wall_us,
                        peak_force_n: peak_force,
                        min_clearance_m: min_clear,
                        fault: SafetyFault::NONE,
                    },
                    tr,
                )
            }
            Err(fault) => {
                // A failed look says nothing about how the thing is to be handled.
                if !cmd.primary.is_empty()
                    && cmd.op != CommandOp::InspectView as u32
                    && matches!(
                        fault.kind,
                        FaultKind::ForceLimitExceeded
                            | FaultKind::MotionStalled
                            | FaultKind::SweptCollision
                    )
                {
                    ctx.mem.skills.record_contact_fault(
                        cmd.primary.class_hash,
                        fault.kind,
                        self.cfg.safety.default_force_limit_n as f32,
                        self.cfg.spatial.safety_clearance_m,
                        self.cfg.spatial.voxel_size_m,
                        self.cfg.robot.gripper_finger_length_m as f32 * 2.0,
                    );
                }
                ctx.mem.deltas.push(
                    backend.state().timestamp_ns,
                    DeltaEventKind::SafetyFaultRaised,
                    fault.subject,
                    fault.blocker,
                    fault.vec_a,
                    fault.metric_a,
                    fault.kind,
                );
                let fault_link = if fault.kind == FaultKind::SweptCollision {
                    self.cfg
                        .robot
                        .link_capsules
                        .get(fault.link_or_code as usize)
                        .map(|c| c.name_str())
                        .unwrap_or("held_payload")
                } else {
                    ""
                };
                let tr = ctx.trace.finalize(
                    cmd.cmd_id,
                    cmd.op,
                    false,
                    false,
                    self.cfg.robot.dof as u8,
                    total_wall_us,
                    sim_end_ns,
                    ccd_checks,
                    peak_force,
                    min_clear,
                    fault,
                    fault_link,
                );
                (
                    CommandReceipt {
                        cmd_id: cmd.cmd_id,
                        ok: 0,
                        auto_cleared_blocker: 0,
                        _pad: [0; 2],
                        duration_us: total_wall_us,
                        peak_force_n: peak_force,
                        min_clearance_m: min_clear,
                        fault,
                    },
                    tr,
                )
            }
        };

        self.last_trace = trace;
        if let Some(bus) = shm {
            self.mem.publish_to_shm(bus);
            bus.publish_trace(&trace);
            bus.publish_receipt(receipt);
            bus.set_active_cmd(0);
        }
        receipt
    }
}
