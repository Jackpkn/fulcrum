//! Verified Active Wrist-Camera Inspection Skill (`CommandOp::InspectView`).
//!
//! Moves the eye-in-hand camera cleanly to a swept-verified vantage above a target object or 3D
//! ROI (occluded container interior, drawer pocket, or behind clutter), forces a close-up
//! `wrist_cam` depth + visibility carve pass into `WorldMemory`, and exposes newly revealed
//! clusters in shared memory without modifying payload state.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use fulcrum_types::{FaultKind, ObjectKey, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

pub fn execute_inspect_view(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    target_xyz: [f32; 3],
    standoff_m: f32,
) -> Result<(), SafetyFault> {
    // The camera rides on the hand, so it can never move above what the hand holds.
    if ctx.held.is_some_and(|h| h.key == target_key) {
        return Err(SafetyFault::simple(FaultKind::GripperOccupied));
    }
    let now_ns = backend.state().timestamp_ns;
    let center = if !target_key.is_empty() {
        let slot = *ctx.mem.objects.require_tracked(
            target_key,
            now_ns,
            ctx.cfg.spatial.tracking_max_age_ns,
        )?;
        [
            slot.pos_world[0],
            slot.pos_world[1],
            slot.pos_world[2] + slot.half_extents[2],
        ]
    } else {
        target_xyz
    };

    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_vantage_z = table_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + ctx.cfg.spatial.safety_clearance_m as f64
        + 0.14;
    let max_vantage_z = (ctx.cfg.robot.workspace_max_m[2] - 0.04).max(min_vantage_z);
    let standoff = if standoff_m > 0.05 {
        standoff_m as f64
    } else {
        0.24
    };
    let vantage_z = (center[2] as f64 + standoff).clamp(min_vantage_z, max_vantage_z);
    let vantage = Vector3::new(center[0] as f64, center[1] as f64, vantage_z);
    let rot = SkillContext::top_down_rot();

    let t0 = Instant::now();
    let sim0 = backend.state().timestamp_ns;
    let excluded: Vec<ObjectKey> = if let Some(h) = ctx.held {
        vec![h.key]
    } else {
        Vec::new()
    };
    let hold_key = ctx.held.map_or(ObjectKey::EMPTY, |h| h.key);
    let jaw_w = ctx
        .held
        .map_or(ctx.cfg.robot.gripper_max_width_m, |h| h.grip_cmd_width_m);

    let (path, _) = ctx.plan_verified_to_pose(backend, vantage, rot, hold_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &path,
        jaw_w,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;

    let fk_now = backend.forward_kinematics(&backend.state().q);
    ctx.mem.inspect_anchor = Some([
        fk_now.ee_pos.x as f32,
        fk_now.ee_pos.y as f32,
        fk_now.ee_pos.z as f32,
    ]);
    ctx.sync_held_slot_pose(backend);
    backend.perceive_inspect(ctx.mem, ctx.cloud_scratch);
    ctx.claim_payload_voxels(backend);

    ctx.trace.push_stage(
        "inspect_wrist",
        t0.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim0) / 1_000_000,
    );
    Ok(())
}
