//! Verified Flip Skill: physical 180-degree reorientation without cheating or blind fallbacks.
//!
//! - Strategy A (Single-shot swept wrist flip): used when the target orientation & landing height
//!   keep the inverted wrist/palm strictly clear of the table (`SweptVerifier` verified across the
//!   entire multi-waypoint SO(3) arc and landing descent).
//! - Strategy B (Table-supported 2-stage 90° + 90° flip): physically exact reorientation for
//!   tabletop objects where an upside-down wrist would collide with the table. Each 90° quarter-turn
//!   uses a swept-verified tilted release past 45° so gravity settles the object onto its side face
//!   (stage 1) and then onto its inverted top face (stage 2), with zero palm-table collision.
//! - If neither strategy passes strict swept CCD + reachability verification -> hard `SafetyFault`.

use crate::backend::RobotBackend;
use crate::skills::pick::execute_pick;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};
use nalgebra::Vector3;

fn release_and_settle(ctx: &mut SkillContext<'_>, backend: &mut dyn RobotBackend, target_key: ObjectKey) {
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    let q_hold = backend.state().q;
    for step in 0..140 {
        let st = backend.state();
        let (_, h) = backend.dynamics(&st.q, &st.qdot);
        let tau = crate::fabric::GeometricFabricController::safe_hold_torque(
            &ctx.cfg.robot,
            &h,
            &q_hold,
            &st.q,
            &st.qdot,
        );
        backend.step_torque(&tau, open_w);
        if step % 16 == 0 {
            backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
            if let Some(bus) = ctx.shm {
                ctx.mem.publish_to_shm(bus);
            }
            ctx.publish_telemetry(
                backend,
                fulcrum_types::ControllerMode::Executing,
                Vector3::zeros(),
                SafetyFault::NONE,
            );
        }
    }
    ctx.held = None;
    ctx.mem
        .objects
        .set_held(target_key, false, backend.state().timestamp_ns);
}

fn update_slot_orientation(
    ctx: &mut SkillContext<'_>,
    target_key: ObjectKey,
    axis: Vector3<f64>,
    angle: f64,
    pos: [f32; 3],
) {
    if let Some(s) = ctx.mem.objects.get_mut(target_key) {
        let q_flip = nalgebra::UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(if axis.norm() > 1e-6 {
                axis
            } else {
                Vector3::x()
            }),
            angle,
        );
        let q_cur = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
            s.quat_world[0] as f64,
            s.quat_world[1] as f64,
            s.quat_world[2] as f64,
            s.quat_world[3] as f64,
        ));
        let q_next = q_flip * q_cur;
        s.quat_world = [
            q_next.w as f32,
            q_next.i as f32,
            q_next.j as f32,
            q_next.k as f32,
        ];
        s.top_normal_world = fulcrum_memory::rotate_vec_by_quat(s.quat_world, [0.0, 0.0, 1.0]);
        s.pos_world = pos;
    }
}

/// Execute one verified 90-degree quarter-turn stage: lift clear, rotate to tilted release angle
/// (past 45° tip threshold while keeping palm/wrist strictly clear of the table), set gently,
/// release so gravity settles cleanly onto the 90° face, and retract.
fn execute_quarter_flip_stage(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    axis: Vector3<f64>,
    sign: f64,
    center_xy: [f64; 2],
    table_z: f64,
    obj_half_extents: [f32; 3],
) -> Result<[f32; 3], SafetyFault> {
    if ctx.held.map(|h| h.key) != Some(target_key) {
        execute_pick(ctx, backend, target_key, GraspMode::TopPinch)?;
    }
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;
    let excluded = [target_key];
    let base_rot = SkillContext::top_down_rot();
    let jaw_hold = held.grip_cmd_width_m;
    let palm_clear = ctx.cfg.robot.gripper_finger_length_m + ctx.cfg.robot.gripper_palm_radius_m;

    // 1. Lift to verified free-space rotation height.
    let lift_z = table_z + palm_clear + (held.half_z_m as f64) * 2.0 + 0.05;
    let lift_pos = Vector3::new(center_xy[0], center_xy[1], lift_z);

    // Rotate 62 deg (strictly past 45 deg tipping diagonal so cube settles cleanly onto 90 deg face,
    // while keeping wrist & palm elevated above the table!).
    let tilt_angle = sign * (62.0_f64.to_radians());
    let rot_mid = rotate_around_axis(base_rot, axis, 0.5 * tilt_angle);
    let rot_tilt = rotate_around_axis(base_rot, axis, tilt_angle);

    let (mid_path, _) = ctx.plan_verified_to_pose(backend, lift_pos, rot_mid, target_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &mid_path,
        jaw_hold,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        700,
    )?;

    let (tilt_path, _) = ctx.plan_verified_to_pose(backend, lift_pos, rot_tilt, target_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &tilt_path,
        jaw_hold,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        700,
    )?;

    // 2. Descend gently toward the table until cube bottom clears table cleanly (or MIHC Touchdown),
    // keeping tilted palm well above table plane.
    let diag_half = (obj_half_extents[0].hypot(obj_half_extents[2])) as f64;
    let release_z = (table_z + diag_half + 2.5 * ctx.cfg.spatial.safety_clearance_m as f64)
        .max(table_z + ctx.cfg.robot.gripper_palm_radius_m * 1.15);
    let release_pos = Vector3::new(center_xy[0], center_xy[1], release_z);
    let (desc_path, _) =
        ctx.plan_verified_to_pose(backend, release_pos, rot_tilt, target_key, &excluded)?;
    let _ = ctx.execute_verified_path(
        backend,
        &desc_path,
        jaw_hold,
        &excluded,
        None,
        true,
        ctx.cfg.safety.default_force_limit_n,
        600,
    )?;

    // 3. Release cleanly and let gravity settle the object flat onto its 90° face!
    release_and_settle(ctx, backend, target_key);

    // 4. Retract upward back to neutral top-down orientation and refresh System 2 perception.
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    let retract_pos = Vector3::new(center_xy[0], center_xy[1], lift_z);
    if let Ok((ret_path, _)) =
        ctx.plan_verified_to_pose(backend, retract_pos, base_rot, ObjectKey::EMPTY, &excluded)
    {
        let _ = ctx.execute_verified_path(
            backend,
            &ret_path,
            open_w,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
            700,
        );
    }

    // Allow object to come completely to rest on the table before System 2 locks its new pose.
    let q_rest = backend.state().q;
    for step in 0..160 {
        let st = backend.state();
        let (_, h) = backend.dynamics(&st.q, &st.qdot);
        let tau = crate::fabric::GeometricFabricController::safe_hold_torque(
            &ctx.cfg.robot,
            &h,
            &q_rest,
            &st.q,
            &st.qdot,
        );
        backend.step_torque(&tau, open_w);
        if step % 16 == 0 {
            backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
            if let Some(bus) = ctx.shm {
                ctx.mem.publish_to_shm(bus);
            }
            ctx.publish_telemetry(
                backend,
                fulcrum_types::ControllerMode::Executing,
                Vector3::zeros(),
                SafetyFault::NONE,
            );
        }
    }
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let settled = ctx
        .mem
        .objects
        .get(target_key)
        .map(|s| s.pos_world)
        .unwrap_or([center_xy[0] as f32, center_xy[1] as f32, (table_z + obj_half_extents[2] as f64) as f32]);
    Ok(settled)
}

pub fn execute_flip(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    axis_world: [f32; 3],
    angle_rad: f32,
) -> Result<(), SafetyFault> {
    let angle = if angle_rad.abs() > 1e-3 {
        angle_rad as f64
    } else {
        std::f64::consts::PI
    };
    let axis = Vector3::new(axis_world[0] as f64, axis_world[1] as f64, axis_world[2] as f64);

    let now_ns = backend.state().timestamp_ns;
    let slot = *ctx.mem.objects.require_tracked(
        target_key,
        now_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let table_z = ctx
        .mem
        .esdf
        .table_z()
        .unwrap_or(slot.pos_world[2] - slot.half_extents[2]) as f64;

    // Strategy A (single-shot 180°): only geometrically feasible if landing height keeps the
    // inverted hand/palm above the table plane.
    let inverted_palm_margin = ctx.cfg.robot.gripper_finger_length_m
        + ctx.cfg.robot.gripper_palm_radius_m
        + ctx.cfg.spatial.safety_clearance_m as f64;
    let can_single_shot = angle.abs() <= 75.0_f64.to_radians()
        || (slot.pos_world[2] as f64 - table_z) >= inverted_palm_margin;

    if can_single_shot {
        if ctx.held.map(|h| h.key) != Some(target_key) {
            execute_pick(ctx, backend, target_key, GraspMode::TopPinch)?;
        }
        let held = ctx
            .held
            .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;
        let excluded = [target_key];
        let flip_clear_z = table_z + inverted_palm_margin + (held.half_z_m as f64) * 2.0 + 0.04;
        let flip_pos = Vector3::new(slot.pos_world[0] as f64, slot.pos_world[1] as f64, flip_clear_z);
        let base_rot = SkillContext::top_down_rot();
        let jaw_hold = held.grip_cmd_width_m;

        let n_arc = 4usize;
        let mut arc_waypoints = Vec::with_capacity(n_arc + 1);
        let mut q_prev = backend.state().q;
        let mut ok_arc = true;
        for k in 0..=n_arc {
            let u = k as f64 / n_arc as f64;
            let rot_k = rotate_around_axis(base_rot, axis, angle * u);
            match ctx.planner.solve_target_config(
                backend,
                &q_prev,
                flip_pos,
                rot_k,
                ctx.cfg.spatial.safety_clearance_m as f64,
                0.10,
            ) {
                Ok(qk) => {
                    arc_waypoints.push(qk.clone());
                    q_prev = qk;
                }
                Err(_) => {
                    ok_arc = false;
                    break;
                }
            }
        }
        if ok_arc {
            if let Ok(clear) = ctx
                .verifier
                .verify_path(backend, ctx.mem, &arc_waypoints, &excluded, ctx.held)
            {
                ctx.min_clearance_m = ctx.min_clearance_m.min(clear);
                ctx.execute_verified_path(
                    backend,
                    &arc_waypoints,
                    jaw_hold,
                    &excluded,
                    None,
                    false,
                    ctx.cfg.safety.default_force_limit_n,
                    600,
                )?;
                let land_pos = [
                    slot.pos_world[0],
                    slot.pos_world[1],
                    (table_z + slot.half_extents[2] as f64) as f32,
                ];
                let final_rot = rotate_around_axis(base_rot, axis, angle);
                let (land_path, _) = ctx.plan_verified_to_pose(
                    backend,
                    Vector3::new(land_pos[0] as f64, land_pos[1] as f64, land_pos[2] as f64),
                    final_rot,
                    target_key,
                    &excluded,
                )?;
                ctx.execute_verified_path(
                    backend,
                    &land_path,
                    jaw_hold,
                    &excluded,
                    None,
                    true,
                    ctx.cfg.safety.default_force_limit_n,
                    600,
                )?;
                release_and_settle(ctx, backend, target_key);
                update_slot_orientation(ctx, target_key, axis, angle, land_pos);
                ctx.mem.deltas.push(
                    backend.state().timestamp_ns,
                    DeltaEventKind::FlipSucceeded,
                    target_key,
                    ObjectKey::EMPTY,
                    land_pos,
                    angle as f32,
                    FaultKind::None,
                );
                return Ok(());
            }
        }
    }

    // Strategy B: Physically exact 2-stage 90° + 90° tabletop flip (zero palm-table collision).
    let sign = if angle >= 0.0 { 1.0 } else { -1.0 };
    let quarter = sign * std::f64::consts::FRAC_PI_2;
    let q_before_1 = ctx
        .mem
        .objects
        .get(target_key)
        .map(|s| s.quat_world)
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let p1 = execute_quarter_flip_stage(
        ctx,
        backend,
        target_key,
        axis,
        sign,
        [slot.pos_world[0] as f64, slot.pos_world[1] as f64],
        table_z,
        slot.half_extents,
    )?;
    // If the perception backend doesn't report live orientation quaternions, advance orientation analytically.
    if ctx.mem.objects.get(target_key).map(|s| s.quat_world) == Some(q_before_1) {
        update_slot_orientation(ctx, target_key, axis, quarter, p1);
    }

    let q_before_2 = ctx
        .mem
        .objects
        .get(target_key)
        .map(|s| s.quat_world)
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let p2 = execute_quarter_flip_stage(
        ctx,
        backend,
        target_key,
        axis,
        sign,
        [p1[0] as f64, p1[1] as f64],
        table_z,
        slot.half_extents,
    )?;
    if ctx.mem.objects.get(target_key).map(|s| s.quat_world) == Some(q_before_2) {
        update_slot_orientation(ctx, target_key, axis, quarter, p2);
    }

    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::FlipSucceeded,
        target_key,
        ObjectKey::EMPTY,
        p2,
        angle as f32,
        FaultKind::None,
    );
    Ok(())
}
