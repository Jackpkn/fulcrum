//! Verified Pick Skill: swept-volume collision check, `SkillCache` force priors,
//! live System 2 disturbance tracking during approach, and MIHC slip verification.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::swept::HeldVolume;
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};
use nalgebra::Vector3;

/// Extract world-Z yaw angle from `[w, x, y, z]` quaternion, folded into `[-pi/2, +pi/2]`
/// (parallel 2-finger grippers are 180-degree symmetric, avoiding unnecessary wrist flips).
pub fn object_grasp_yaw_rad(quat_world: [f32; 4], half_extents: [f32; 3]) -> f64 {
    let (w, x, y, z) = (
        quat_world[0] as f64,
        quat_world[1] as f64,
        quat_world[2] as f64,
        quat_world[3] as f64,
    );
    let mut yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    // Parallel jaws open along EE local Y: if object is narrower along local X, rotate 90 deg.
    if half_extents[0] + 1e-4 < half_extents[1] {
        yaw += std::f64::consts::FRAC_PI_2;
    }
    while yaw > std::f64::consts::FRAC_PI_2 {
        yaw -= std::f64::consts::PI;
    }
    while yaw < -std::f64::consts::FRAC_PI_2 {
        yaw += std::f64::consts::PI;
    }
    yaw
}

pub fn execute_pick(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
) -> Result<(), SafetyFault> {
    let now_ns = backend.state().timestamp_ns;
    let slot = *ctx.mem.objects.require_tracked(
        target_key,
        now_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    // Automatically align gripper yaw to the object's live orientation (handles arbitrary human rotation!).
    let yaw = object_grasp_yaw_rad(slot.quat_world, slot.half_extents);
    let aligned = crate::skills::rotate_around_axis(
        SkillContext::top_down_rot(),
        Vector3::z(),
        yaw,
    );
    execute_pick_with_rot(ctx, backend, target_key, requested_mode, aligned)
}

pub fn execute_pick_with_rot(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
    rot: nalgebra::Matrix3<f64>,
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

    let grasp_width = (2.0 * slot.half_extents[0].min(slot.half_extents[1])) as f64;
    if grasp_width > ctx.cfg.robot.gripper_max_width_m {
        return Err(SafetyFault::unreachable(10, slot.pos_world));
    }

    // Consult object-centric SkillCache[class_hash] for local offset & learned grip force.
    let default_force = (ctx.cfg.safety.default_force_limit_n as f32) * (1.0 - 0.5 * slot.fragility);
    let skill = *ctx.mem.skills.get_or_init(
        target_key.class_hash,
        default_force,
        ctx.cfg.spatial.safety_clearance_m,
    );
    let max_insert = 0.65 * ctx.cfg.robot.gripper_finger_length_m;
    let table_floor_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let top_z = slot.pos_world[2] as f64 + slot.half_extents[2] as f64;
    let min_safe_ee_z = (table_floor_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + 1.5 * ctx.cfg.spatial.safety_clearance_m as f64)
        .min((top_z - 0.35 * slot.half_extents[2] as f64).max(table_floor_z + ctx.cfg.robot.gripper_tip_overhang_m + 0.005));
    let approach_clear = (skill.approach_clearance_m as f64)
        .max(ctx.cfg.robot.gripper_finger_length_m * 0.9);
    let grasp_z = (slot.pos_world[2] as f64 + skill.local_grasp_offset[2] as f64)
        .max(top_z - max_insert)
        .max(min_safe_ee_z);
    let grasp_pos = Vector3::new(
        (slot.pos_world[0] + skill.local_grasp_offset[0]) as f64,
        (slot.pos_world[1] + skill.local_grasp_offset[1]) as f64,
        grasp_z,
    );
    let pre_pos = Vector3::new(grasp_pos.x, grasp_pos.y, top_z + approach_clear);
    let excluded = [target_key];

    // If default grasp yaw clips a neighbor with open fingers, try a 90° wrist-yaw grasp
    // (still strictly swept-CCD verified — zero unsafe fallback!).
    let yaw90_rot = crate::skills::rotate_around_axis(rot, Vector3::z(), std::f64::consts::FRAC_PI_2);
    let alt_width = (2.0 * slot.half_extents[0].max(slot.half_extents[1])) as f64;
    let can_try_yaw90 = alt_width <= ctx.cfg.robot.gripper_max_width_m;

    let mut chosen_rot = rot;
    let (pre_path, _) = match ctx.plan_verified_to_pose(backend, pre_pos, rot, target_key, &excluded) {
        Ok(p) => p,
        Err(first_err) if can_try_yaw90 => {
            match ctx.plan_verified_to_pose(backend, pre_pos, yaw90_rot, target_key, &excluded) {
                Ok(p90) => {
                    chosen_rot = yaw90_rot;
                    p90
                }
                Err(_) => return Err(first_err),
            }
        }
        Err(e) => return Err(e),
    };

    // 1. Verified pre-grasp approach (returns BlockedBy(blocker) if clutter blocks all yaws!).
    let t_pre = std::time::Instant::now();
    let sim_pre = backend.state().timestamp_ns;
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    ctx.execute_verified_path(
        backend,
        &pre_path,
        open_w,
        &excluded,
        Some((
            target_key,
            Vector3::new(0.0, 0.0, slot.half_extents[2] as f64 + approach_clear),
        )),
        false,
        ctx.cfg.safety.default_force_limit_n,
        900,
    )?;
    ctx.trace.push_stage(
        "pick_pre",
        t_pre.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_pre) / 1_000_000,
    );

    // 2. Re-read live pose from System 2 (handles mid-approach human nudge with ZERO VLM call!).
    let t_desc = std::time::Instant::now();
    let sim_desc = backend.state().timestamp_ns;
    let live_slot = *ctx.mem.objects.require_tracked(
        target_key,
        backend.state().timestamp_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let live_top_z = live_slot.pos_world[2] as f64 + live_slot.half_extents[2] as f64;
    let live_grasp_z = (live_slot.pos_world[2] as f64 + skill.local_grasp_offset[2] as f64)
        .max(live_top_z - max_insert)
        .max(min_safe_ee_z);
    let live_grasp = Vector3::new(
        (live_slot.pos_world[0] + skill.local_grasp_offset[0]) as f64,
        (live_slot.pos_world[1] + skill.local_grasp_offset[1]) as f64,
        live_grasp_z,
    );
    let grasp_z_above_center = (live_grasp_z - live_slot.pos_world[2] as f64).max(0.0);
    let (desc_path, _) = match ctx.plan_verified_to_pose(
        backend,
        live_grasp,
        chosen_rot,
        target_key,
        &excluded,
    ) {
        Ok(p) => p,
        Err(first_err) if can_try_yaw90 && chosen_rot == rot => {
            // Rotate wrist 90° at pre_pos so open fingers clear side neighbor during descent!
            let (rot_path, _) = ctx
                .plan_verified_to_pose(backend, pre_pos, yaw90_rot, target_key, &excluded)
                .map_err(|_| first_err)?;
            ctx.execute_verified_path(
                backend,
                &rot_path,
                open_w,
                &excluded,
                None,
                false,
                ctx.cfg.safety.default_force_limit_n,
                500,
            )?;
            chosen_rot = yaw90_rot;
            ctx.plan_verified_to_pose(backend, live_grasp, chosen_rot, target_key, &excluded)
                .map_err(|_| first_err)?
        }
        Err(e) => return Err(e),
    };
    ctx.execute_verified_path(
        backend,
        &desc_path,
        open_w,
        &excluded,
        Some((target_key, Vector3::new(0.0, 0.0, grasp_z_above_center))),
        false,
        ctx.cfg.safety.default_force_limit_n,
        600,
    )?;
    ctx.trace.push_stage(
        "pick_desc",
        t_desc.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_desc) / 1_000_000,
    );

    // 3. Close gripper compliantly (early-exit settle once jaws grip) and verify engagement.
    let t_grip = std::time::Instant::now();
    let sim_grip = backend.state().timestamp_ns;
    let close_w = (grasp_width * 0.72).max(ctx.cfg.robot.gripper_min_width_m);
    ctx.settle_gripper(backend, close_w, 45, 160, false);
    ctx.trace.push_stage(
        "pick_close",
        t_grip.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_grip) / 1_000_000,
    );

    let post_jaw = backend.state().jaw_width_m;
    if post_jaw < ctx.cfg.safety.slip_jaw_collapse_m {
        ctx.mem.skills.record_slip(
            target_key.class_hash,
            ctx.cfg.safety.default_force_limit_n as f32,
            ctx.cfg.spatial.safety_clearance_m,
        );
        let fault = SafetyFault::slip_detected(post_jaw as f32, 0.0);
        ctx.enter_safe_hold(backend, fault);
        return Err(fault);
    }

    // 4. Register held volume (true vertical capsule: lateral half-width radius + full half_z) & lift clear.
    let fk_grasp = backend.forward_kinematics(&backend.state().q);
    let actual_z_above_center = (fk_grasp.ee_pos.z - live_slot.pos_world[2] as f64).max(0.0);
    let obj_rad = live_slot.half_extents[0].max(live_slot.half_extents[1]);
    ctx.held = Some(HeldVolume {
        key: target_key,
        radius_m: obj_rad,
        half_z_m: live_slot.half_extents[2],
        grip_cmd_width_m: close_w,
        offset_ee_local: [0.0, 0.0, actual_z_above_center as f32],
    });
    ctx.mem
        .objects
        .set_held(target_key, true, backend.state().timestamp_ns);

    let t_lift = std::time::Instant::now();
    let sim_lift = backend.state().timestamp_ns;
    let lift_pos = Vector3::new(live_grasp.x, live_grasp.y, live_top_z + approach_clear);
    let (lift_path, _) = match ctx.plan_verified_to_pose(backend, lift_pos, chosen_rot, target_key, &excluded) {
        Ok(p) => p,
        Err(fault) => {
            ctx.settle_gripper(backend, open_w, 35, 100, false);
            ctx.held = None;
            ctx.mem
                .objects
                .set_held(target_key, false, backend.state().timestamp_ns);
            return Err(fault);
        }
    };
    if let Err(fault) = ctx.execute_verified_path(
        backend,
        &lift_path,
        close_w,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        600,
    ) {
        if fault.kind == FaultKind::SlipDetected {
            ctx.held = None;
            ctx.mem
                .objects
                .set_held(target_key, false, backend.state().timestamp_ns);
            ctx.mem.skills.record_slip(
                target_key.class_hash,
                ctx.cfg.safety.default_force_limit_n as f32,
                ctx.cfg.spatial.safety_clearance_m,
            );
        }
        return Err(fault);
    }
    ctx.trace.push_stage(
        "pick_lift",
        t_lift.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_lift) / 1_000_000,
    );

    ctx.mem.skills.record_success(
        target_key.class_hash,
        requested_mode,
        skill.learned_grip_force_n,
        ctx.cfg.spatial.safety_clearance_m,
    );
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::GraspSucceeded,
        target_key,
        ObjectKey::EMPTY,
        live_slot.pos_world,
        post_jaw as f32,
        FaultKind::None,
    );
    Ok(())
}
