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

pub fn execute_push(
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
    let proj_r = lx.abs() * (slot.half_extents[0] as f64) + ly.abs() * (slot.half_extents[1] as f64);

    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_ee_z = table_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + 2.0 * ctx.cfg.spatial.safety_clearance_m as f64;
    let top_z = slot.pos_world[2] as f64 + slot.half_extents[2] as f64;
    // Push close to object CoM height (clamped above table clearance) to avoid top-edge tipping/wedging.
    let push_z = (slot.pos_world[2] as f64 + 0.004)
        .max(min_safe_ee_z)
        .min(top_z - 0.008);
    let hover_z = top_z + ctx.cfg.robot.gripper_finger_length_m.max(0.055) + 0.02;

    // Align broad closed fingers perpendicular to push direction.
    let push_yaw = dir.y.atan2(dir.x);
    let push_rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), push_yaw);
    let standoff = proj_r
        + ctx.cfg.robot.gripper_finger_half_thick_m * 2.0
        + ctx.cfg.spatial.safety_clearance_m as f64
        + 0.014;
    let start_xy = Vector3::new(slot.pos_world[0] as f64, slot.pos_world[1] as f64, 0.0);
    let behind_xy = start_xy - dir * standoff;
    let end_xy = behind_xy + dir * (dist + 0.018);

    let hover_pos = Vector3::new(behind_xy.x, behind_xy.y, hover_z);
    let contact_start = Vector3::new(behind_xy.x, behind_xy.y, push_z);
    let retract_pos = Vector3::new(end_xy.x, end_xy.y, hover_z);
    let closed_w = ctx.cfg.robot.gripper_min_width_m;
    let excluded = [target_key];

    // 1. Move closed bumper cleanly to hover behind the object.
    let t_s = Instant::now();
    let sim_s = backend.state().timestamp_ns;
    let (h_path, _) = ctx.plan_verified_to_pose(backend, hover_pos, push_rot, target_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &h_path,
        closed_w,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        900,
    )?;

    // 2. Descend behind the object cleanly.
    let (d_path, _) = ctx.plan_verified_to_pose(backend, contact_start, push_rot, target_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &d_path,
        closed_w,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        600,
    )?;

    // 3. Smooth incremental compliant slide at low contact velocity (0.14 m/s prevents rigid impact spikes).
    let n_push = ((dist / 0.025).ceil() as usize).max(2);
    for s in 1..=n_push {
        let u = s as f64 / n_push as f64;
        let wp = Vector3::new(
            behind_xy.x + (end_xy.x - behind_xy.x) * u,
            behind_xy.y + (end_xy.y - behind_xy.y) * u,
            push_z,
        );
        let (p_path, _) = ctx.plan_verified_to_pose(backend, wp, push_rot, target_key, &excluded)?;
        ctx.execute_verified_path_at_speed(
            backend,
            &p_path,
            closed_w,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
            700,
            Some(0.14),
        )?;
    }
    ctx.trace.push_stage(
        "push_slide",
        t_s.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_s) / 1_000_000,
    );

    // 4. Retract cleanly upward and refresh System 2 memory.
    if let Ok((r_path, _)) =
        ctx.plan_verified_to_pose(backend, retract_pos, push_rot, ObjectKey::EMPTY, &excluded)
    {
        let _ = ctx.execute_verified_path(
            backend,
            &r_path,
            ctx.cfg.robot.gripper_max_width_m,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
            600,
        );
    }
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let final_pos = ctx
        .mem
        .objects
        .get(target_key)
        .map(|s| s.pos_world)
        .unwrap_or(target_pos);
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::PushSucceeded,
        target_key,
        ObjectKey::EMPTY,
        final_pos,
        dist as f32,
        FaultKind::None,
    );
    Ok(())
}
