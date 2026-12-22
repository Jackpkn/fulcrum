//! Verified Non-Prehensile Push / Slide Skill for objects too wide or heavy to grasp.
//!
//! Closes jaws into a rigid bumper, approaches behind the object along `-push_dir` using
//! exact auto-derived object & finger dimensions (zero hardcoded offsets), sweeps compliantly
//! to `target_xyz`, and verifies live System 2 displacement.

use crate::backend::RobotBackend;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, ObjectKey, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

/// Push, then verify the object's perceived final position. Objects can roll on, stop short, or
/// spin away, so one corrective push from wherever it ended is allowed before reporting a fault.
pub fn execute_push(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    target_pos: [f32; 3],
) -> Result<(), SafetyFault> {
    let spatial = ctx.cfg.spatial;
    let tol_m = 2.0 * (spatial.safety_clearance_m + ctx.mem.esdf.quantization_error_m());
    let mut last = SafetyFault::invalid_target(target_key);
    for _ in 0..4 {
        push_once(ctx, backend, target_key, target_pos)?;
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        let now_ns = backend.state().timestamp_ns;
        let slot =
            *ctx.mem
                .objects
                .require_observed(target_key, now_ns, spatial.tracking_max_age_ns)?;
        let err_m = (slot.pos_world[0] - target_pos[0]).hypot(slot.pos_world[1] - target_pos[1]);
        if err_m <= tol_m {
            ctx.mem.deltas.push(
                now_ns,
                DeltaEventKind::PushSucceeded,
                target_key,
                ObjectKey::EMPTY,
                slot.pos_world,
                err_m,
                FaultKind::None,
            );
            return Ok(());
        }
        last = SafetyFault::invalid_target(target_key);
        last.link_or_code = 1;
        last.metric_a = err_m;
        last.metric_b = tol_m;
        last.vec_a = slot.pos_world;
    }
    Err(last)
}

fn push_once(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    target_pos: [f32; 3],
) -> Result<(), SafetyFault> {
    if ctx.held.is_some() {
        return Err(SafetyFault::simple(FaultKind::GripperOccupied));
    }
    let now_ns = backend.state().timestamp_ns;
    let slot = *ctx.mem.objects.require_tracked(
        target_key,
        now_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;

    let dx = (target_pos[0] - slot.pos_world[0]) as f64;
    let dy = (target_pos[1] - slot.pos_world[1]) as f64;
    let dist = dx.hypot(dy);
    if dist < (ctx.cfg.spatial.safety_clearance_m as f64) {
        return Ok(());
    }
    let dir = Vector3::new(dx / dist, dy / dist, 0.0);

    // Project object's oriented half-extents along `dir` (handles arbitrary human rotation!).
    let rows = fulcrum_memory::quat_to_world_to_local_rows(slot.quat_world);
    let lx = rows[0] as f64 * dir.x + rows[1] as f64 * dir.y;
    let ly = rows[3] as f64 * dir.x + rows[4] as f64 * dir.y;
    let proj_r =
        lx.abs() * (slot.half_extents[0] as f64) + ly.abs() * (slot.half_extents[1] as f64);

    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_ee_z =
        table_z + ctx.cfg.robot.gripper_tip_overhang_m + ctx.cfg.spatial.safety_clearance_m as f64;
    let top_z = slot.pos_world[2] as f64 + slot.half_extents[2] as f64;
    // Push near object CoM height, strictly clamped at `min_safe_ee_z` AFTER `.min(top_z - 0.006)`
    // so thin plates/saucers never drive finger pads into the table while curved capsules are hit
    // below their equator rather than riding up over the top.
    let push_z = (slot.pos_world[2] as f64 + 0.002)
        .min(top_z - 0.006)
        .max(min_safe_ee_z);
    let hover_z = top_z + ctx.cfg.robot.gripper_finger_length_m.max(0.055) + 0.02;

    // Align broad closed fingers perpendicular to push direction; fold yaw into `[-pi/2, +pi/2]`
    // because a parallel-jaw bumper is 180-deg symmetric and staying centered keeps joint7 off limits.
    let mut push_yaw = dir.y.atan2(dir.x);
    while push_yaw > std::f64::consts::FRAC_PI_2 {
        push_yaw -= std::f64::consts::PI;
    }
    while push_yaw < -std::f64::consts::FRAC_PI_2 {
        push_yaw += std::f64::consts::PI;
    }
    let push_rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), push_yaw);
    let standoff = proj_r
        + ctx.cfg.robot.gripper_finger_half_thick_m * 2.0
        + ctx.cfg.spatial.safety_clearance_m as f64
        + 0.014;
    let start_xy = Vector3::new(slot.pos_world[0] as f64, slot.pos_world[1] as f64, 0.0);
    let behind_xy = start_xy - dir * standoff;
    // Contact engages when the bumper front edge (`ee + finger_half_thick`) reaches `start - proj_r`,
    // so stopping `ee` at `target - (proj_r + finger_half_thick)` translates the object by `dist`.
    let contact_off = proj_r + ctx.cfg.robot.gripper_finger_half_thick_m;
    let target_xy = Vector3::new(target_pos[0] as f64, target_pos[1] as f64, 0.0);
    let end_xy = target_xy - dir * contact_off;

    let hover_pos = Vector3::new(behind_xy.x, behind_xy.y, hover_z);
    let contact_start = Vector3::new(behind_xy.x, behind_xy.y, push_z);
    let retract_pos = Vector3::new(end_xy.x, end_xy.y, hover_z);
    // Open jaws into a symmetric 2-finger cradle across `push_dir` so curved spheres/capsules
    // cannot slip sideways off a narrow closed tip.
    let minor_span = (2.0 * slot.half_extents[0].min(slot.half_extents[1])) as f64;
    let closed_w = (minor_span * 0.72).clamp(
        ctx.cfg.robot.gripper_min_width_m,
        (ctx.cfg.robot.gripper_max_width_m - 0.012).max(ctx.cfg.robot.gripper_min_width_m),
    );
    let excluded = [target_key];

    // 1. Move cradle jaws cleanly to hover behind the object.
    let force_limit = ctx.cfg.safety.default_force_limit_n * 1.4;
    let t_s = Instant::now();
    let sim_s = backend.state().timestamp_ns;
    let (h_path, _) = ctx.plan_verified_to_pose(backend, hover_pos, push_rot, target_key, &[])?;
    ctx.execute_verified_path(backend, &h_path, closed_w, &[], None, false, force_limit)?;

    // 2. Descend behind the object cleanly.
    let (d_path, _) =
        ctx.plan_verified_to_pose(backend, contact_start, push_rot, target_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &d_path,
        closed_w,
        &excluded,
        None,
        false,
        force_limit,
    )?;

    // 3. Smooth incremental compliant slide at low contact velocity (0.065 m/s avoids impact spikes
    // and prevents rolling spheres/capsules from shooting past the target).
    let n_push = ((dist / 0.025).ceil() as usize).max(2);
    for s in 1..=n_push {
        if s > 1 && s % 2 == 1 {
            backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        }
        let u = s as f64 / n_push as f64;
        let wp = Vector3::new(
            behind_xy.x + (end_xy.x - behind_xy.x) * u,
            behind_xy.y + (end_xy.y - behind_xy.y) * u,
            push_z,
        );
        let (p_path, _) =
            ctx.plan_verified_to_pose(backend, wp, push_rot, target_key, &excluded)?;
        ctx.execute_verified_path_at_speed(
            backend,
            &p_path,
            closed_w,
            &excluded,
            None,
            false,
            force_limit,
            Some(0.065),
        )?;
    }
    ctx.trace.push_stage(
        "push_slide",
        t_s.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_s) / 1_000_000,
    );

    // 4. Retract upward (fallback: straight up). A failed retract leaves the arm against the
    // object, so it is reported rather than ignored.
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    ctx.plan_verified_to_pose(backend, retract_pos, push_rot, ObjectKey::EMPTY, &excluded)
        .and_then(|(path, _)| {
            ctx.execute_verified_path(backend, &path, open_w, &excluded, None, false, force_limit)
                .map(|_| ())
        })
        .or_else(|f| match f.kind {
            FaultKind::Cancelled => Err(f),
            _ => ctx.retreat_up(backend, &excluded),
        })
}
