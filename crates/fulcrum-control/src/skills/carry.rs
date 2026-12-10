//! Consolidated Self-Checking `carry(object, destination)` Skill (Robota-RSI Sec 2.3).
//!
//! Packages the complete recurring pick-and-place subgoal into one verified native skill:
//!   1. Locate `source` (and optional `dest_target` container/surface) in System 2.
//!   2. Dual-endpoint feasibility dry-run BEFORE sending any motor torque (Eq. 9):
//!      checks both grasp pose and destination pose reachability so unreachable tasks
//!      return `Refused(UnreachablePose)` immediately without touching the scene.
//!   3. Execute orientation-aware `pick` + live-tracked `place`.
//!   4. Post-placement physical verification via System 2: measure actual horizontal error
//!      `||p_actual - p_goal||`, execute bounded local recovery (R=1 re-pick & re-place)
//!      on near-miss, and log verified placement accuracy in `EpisodicDeltaLog`.

use crate::backend::RobotBackend;
use crate::skills::pick::{execute_pick, object_grasp_yaw_rad};
use crate::skills::place::execute_place;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

/// Resolve target placement XYZ either from a live `dest_target` object (placing centered on top
/// or inside a container) or directly from an explicit world XYZ coordinate.
fn resolve_dest_xyz(
    ctx: &SkillContext<'_>,
    src_hz: f32,
    dest_target: ObjectKey,
    dest_xyz: [f32; 3],
    now_ns: u64,
) -> Result<[f32; 3], SafetyFault> {
    if !dest_target.is_empty() {
        let dst = *ctx.mem.objects.require_tracked(
            dest_target,
            now_ns,
            ctx.cfg.spatial.tracking_max_age_ns,
        )?;
        let z_place = if dst.is_container != 0 {
            // Drop cleanly inside a container slightly above its bottom.
            (dst.pos_world[2] - dst.half_extents[2] * 0.35 + src_hz).max(dst.pos_world[2])
        } else {
            // Place cleanly centered atop the target support surface.
            dst.pos_world[2] + dst.half_extents[2] + src_hz + 0.002
        };
        Ok([dst.pos_world[0], dst.pos_world[1], z_place])
    } else {
        Ok(dest_xyz)
    }
}

pub fn execute_carry(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    source_key: ObjectKey,
    dest_target: ObjectKey,
    dest_xyz: [f32; 3],
    grasp_mode: GraspMode,
) -> Result<(), SafetyFault> {
    if ctx.held.is_some() && ctx.held.map(|h| h.key) != Some(source_key) {
        return Err(SafetyFault::simple(FaultKind::GripperOccupied));
    }
    if !dest_target.is_empty() && source_key == dest_target {
        return Err(SafetyFault::invalid_target(source_key));
    }

    let t_dry = Instant::now();
    let sim_dry = backend.state().timestamp_ns;
    let src_slot = *ctx.mem.objects.require_tracked(
        source_key,
        sim_dry,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let goal_xyz = resolve_dest_xyz(ctx, src_slot.half_extents[2], dest_target, dest_xyz, sim_dry)?;

    // Stage 1: Dual-endpoint IK feasibility dry-run BEFORE moving a single millimeter (Eq. 9).
    let q_now = backend.state().q;
    let grasp_yaw = object_grasp_yaw_rad(src_slot.quat_world, src_slot.half_extents);
    let grasp_rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), grasp_yaw);
    let grasp_pt = Vector3::new(
        src_slot.pos_world[0] as f64,
        src_slot.pos_world[1] as f64,
        src_slot.pos_world[2] as f64 + 0.004,
    );
    let q_grasp = ctx
        .planner
        .solve_target_config(backend, &q_now, grasp_pt, grasp_rot, 0.012, 0.10)?;

    let place_hover = Vector3::new(
        goal_xyz[0] as f64,
        goal_xyz[1] as f64,
        (goal_xyz[2] as f64 + ctx.cfg.robot.gripper_finger_length_m.max(0.06)).min(0.45),
    );
    let _q_place = ctx.planner.solve_target_config(
        backend,
        &q_grasp,
        place_hover,
        SkillContext::top_down_rot(),
        0.014,
        0.12,
    )?;
    ctx.trace.push_stage(
        "carry_dry_run",
        t_dry.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_dry) / 1_000_000,
    );

    // Stage 2 + 3 + 4: Pick -> Place -> Physical post-placement verification (bounded R=1 retry).
    let extra_excl: Vec<ObjectKey> = if !dest_target.is_empty() {
        vec![dest_target]
    } else {
        Vec::new()
    };
    let max_attempts = 2usize;
    let verify_tol_m = (ctx.cfg.spatial.safety_clearance_m * 4.5).max(0.032);

    for attempt in 0..max_attempts {
        if ctx.held.map(|h| h.key) != Some(source_key) {
            execute_pick(ctx, backend, source_key, grasp_mode)?;
        }
        // Re-read live destination right before placing (tracks moving trays/plates!).
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        let live_goal = resolve_dest_xyz(
            ctx,
            src_slot.half_extents[2],
            dest_target,
            dest_xyz,
            backend.state().timestamp_ns,
        )?;
        execute_place(ctx, backend, live_goal, &extra_excl)?;

        // Physical postcondition check in System 2.
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        if let Some(after) = ctx.mem.objects.get(source_key) {
            let ex = after.pos_world[0] - live_goal[0];
            let ey = after.pos_world[1] - live_goal[1];
            let final_err_m = ex.hypot(ey);
            if final_err_m <= verify_tol_m {
                ctx.mem.deltas.push(
                    backend.state().timestamp_ns,
                    DeltaEventKind::CarrySucceeded,
                    source_key,
                    dest_target,
                    after.pos_world,
                    final_err_m,
                    FaultKind::None,
                );
                return Ok(());
            }
            if attempt + 1 >= max_attempts {
                // Bounded local recovery exhausted -> fail honestly (zero silent lying).
                let mut fault = SafetyFault::invalid_target(source_key);
                fault.metric_a = final_err_m;
                fault.metric_b = verify_tol_m;
                fault.vec_a = after.pos_world;
                return Err(fault);
            }
        } else {
            return Err(SafetyFault::tracking_lost(source_key, 0.0));
        }
    }

    Ok(())
}
