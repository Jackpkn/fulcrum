//! Verified Stack Skill: geometric flatness + support-polygon CoM stability check before motion.
//! Refuses with hard `SafetyFault::UnstableStack` if stacking would tip — zero blind fallback.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::pick::execute_pick;
use crate::skills::place::execute_place;
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};

/// Pre-flight physical stability check for placing `top_key` onto `base_key`.
/// Returns exact target center `[x, y, z]` if provably stable, or `SafetyFault::UnstableStack`.
pub fn validate_stack_geometry(
    ctx: &SkillContext<'_>,
    top_key: ObjectKey,
    base_key: ObjectKey,
    now_ns: u64,
) -> Result<[f32; 3], SafetyFault> {
    if top_key == base_key {
        return Err(SafetyFault::invalid_target(top_key));
    }
    let top =
        *ctx.mem
            .objects
            .require_tracked(top_key, now_ns, ctx.cfg.spatial.tracking_max_age_ns)?;
    let base =
        *ctx.mem
            .objects
            .require_tracked(base_key, now_ns, ctx.cfg.spatial.tracking_max_age_ns)?;

    // 1. Base top face must be level within `stack_max_surface_tilt_rad`.
    let nz = base.top_normal_world[2].clamp(-1.0, 1.0);
    let tilt_rad = nz.acos() as f64;
    if tilt_rad > ctx.cfg.safety.stack_max_surface_tilt_rad {
        return Err(SafetyFault::unstable_stack(
            top_key,
            base_key,
            tilt_rad as f32,
            ctx.cfg.safety.stack_max_surface_tilt_rad as f32,
        ));
    }

    // 2. Top object footprint must fit inside base support radius with CoM stability margin.
    let base_support_r = base.half_extents[0].min(base.half_extents[1]);
    let top_foot_r = top.half_extents[0].min(top.half_extents[1]);
    let max_allowed_top_r =
        base_support_r / (1.0 - ctx.cfg.safety.stack_com_margin_ratio as f32).max(0.1);
    if base_support_r <= 0.0 || top_foot_r > max_allowed_top_r {
        return Err(SafetyFault::unstable_stack(
            top_key,
            base_key,
            top_foot_r,
            max_allowed_top_r,
        ));
    }

    let stack_z = base.pos_world[2] + base.half_extents[2] + top.half_extents[2];
    Ok([base.pos_world[0], base.pos_world[1], stack_z])
}

pub fn execute_stack(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    top_key: ObjectKey,
    base_key: ObjectKey,
) -> Result<(), SafetyFault> {
    let now_ns = backend.state().timestamp_ns;
    let stack_xyz = validate_stack_geometry(ctx, top_key, base_key, now_ns)?;

    if ctx.held.map(|h| h.key) != Some(top_key) {
        execute_pick(ctx, backend, top_key, GraspMode::TopPinch)?;
    }

    // Re-read base pose live from System 2 right before placing (zero VLM replan if base nudged!).
    let live_stack_xyz =
        validate_stack_geometry(ctx, top_key, base_key, backend.state().timestamp_ns)?;
    let _ = stack_xyz;

    execute_place(ctx, backend, live_stack_xyz, &[base_key])?;

    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::StackSucceeded,
        top_key,
        base_key,
        live_stack_xyz,
        0.0,
        FaultKind::None,
    );
    Ok(())
}
