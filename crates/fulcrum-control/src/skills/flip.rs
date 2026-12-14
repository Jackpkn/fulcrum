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
use crate::skills::pick::{execute_pick, execute_pick_with_rot};
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};
use nalgebra::Vector3;

fn release_and_settle(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
) {
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    ctx.settle_gripper(backend, open_w, 50, 120, true);
    ctx.held = None;
    ctx.mem
        .objects
        .set_held(target_key, false, backend.state().timestamp_ns);
}

/// Verify from System 2 perception that the object's top face turned by `angle` about `axis`.
/// A face-settled rigid body either landed on the expected face or on another one, so the
/// decision boundary is half a quarter turn. Unobservable orientation is reported, never assumed.
fn verify_quarter_turn(
    ctx: &SkillContext<'_>,
    target_key: ObjectKey,
    quat_before: [f32; 4],
    axis: Vector3<f64>,
    angle: f64,
) -> Result<(), SafetyFault> {
    let slot = ctx
        .mem
        .objects
        .get(target_key)
        .ok_or_else(|| SafetyFault::tracking_lost(target_key, 0.0))?;
    let n_before = fulcrum_memory::rotate_vec_by_quat(quat_before, [0.0, 0.0, 1.0]);
    let n_before = Vector3::new(n_before[0] as f64, n_before[1] as f64, n_before[2] as f64);
    let expected = rotate_around_axis(nalgebra::Matrix3::identity(), axis, angle) * n_before;
    let n_obs = fulcrum_memory::rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
    let observed = Vector3::new(n_obs[0] as f64, n_obs[1] as f64, n_obs[2] as f64);
    let err = expected.angle(&observed);
    if err <= std::f64::consts::FRAC_PI_4 {
        return Ok(());
    }
    let mut fault = SafetyFault::invalid_target(target_key);
    fault.metric_a = err as f32;
    fault.metric_b = std::f64::consts::FRAC_PI_4 as f32;
    fault.vec_a = [observed.x as f32, observed.y as f32, observed.z as f32];
    Err(fault)
}

/// Construct a top-down grasp frame whose wide palm Y-axis aligns with `axis_world` so
/// rotating around `axis_world` keeps the wide gripper housing horizontal (never dipping a
/// palm corner into the table!).
fn flip_aligned_top_down(axis_world: Vector3<f64>) -> nalgebra::Matrix3<f64> {
    let mut y_ee = Vector3::new(axis_world.x, axis_world.y, 0.0);
    if y_ee.norm() < 1e-6 {
        y_ee = Vector3::y();
    } else {
        y_ee = y_ee.normalize();
    }
    let z_ee = Vector3::new(0.0, 0.0, -1.0);
    let x_ee = y_ee.cross(&z_ee).normalize();
    nalgebra::Matrix3::from_columns(&[x_ee, y_ee, z_ee])
}

/// Execute one verified 90-degree quarter-turn stage: lift clear, align wide palm along flip axis,
/// rotate past 45° tip threshold while keeping wrist & palm strictly clear of the table, release
/// cleanly from low height so gravity settles flat onto the 90° face, and retract.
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
    let aligned_rot = flip_aligned_top_down(axis);
    if ctx.held.map(|h| h.key) != Some(target_key) {
        execute_pick_with_rot(
            ctx,
            backend,
            target_key,
            GraspMode::TopPinch,
            aligned_rot,
            false,
        )?;
    }
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;
    let excluded = [target_key];
    let base_rot = aligned_rot;
    let jaw_hold = held.grip_cmd_width_m;
    let palm_clear = ctx
        .cfg
        .robot
        .wrist_length_m
        .max(ctx.cfg.robot.gripper_finger_length_m + ctx.cfg.robot.gripper_palm_radius_m);

    // 1. Lift to verified free-space rotation height (respects true auto-derived wrist length!).
    let lift_z = table_z + palm_clear + (held.half_z_m as f64) * 1.5 + 0.03;
    let lift_pos = Vector3::new(center_xy[0], center_xy[1], lift_z);

    // Tilt 62 deg cleanly around `axis` (palm Y-axis ALREADY aligned with `axis` — zero yaw spin!).
    let tilt_angle = sign * (62.0_f64.to_radians());
    let rot_tilt = rotate_around_axis(aligned_rot, axis, tilt_angle);

    let (tilt_path, _) =
        ctx.plan_verified_to_pose(backend, lift_pos, rot_tilt, target_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &tilt_path,
        jaw_hold,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;

    // 2. Descend gently to low release height (~1.4 cm above table) so the object settles cleanly
    // onto its 90° face without bouncing, while keeping the aligned palm & upper wrist clear.
    let diag_half = (obj_half_extents[0].hypot(obj_half_extents[2])) as f64;
    let release_z = table_z + diag_half + 1.5 * ctx.cfg.spatial.safety_clearance_m as f64;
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
        );
    }

    // Allow object to come cleanly to rest on the table before System 2 locks its new pose.
    ctx.settle_gripper(backend, open_w, 90, 120, true);
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let settled = ctx
        .mem
        .objects
        .get(target_key)
        .map(|s| s.pos_world)
        .unwrap_or([
            center_xy[0] as f32,
            center_xy[1] as f32,
            (table_z + obj_half_extents[2] as f64) as f32,
        ]);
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
    let axis = Vector3::new(
        axis_world[0] as f64,
        axis_world[1] as f64,
        axis_world[2] as f64,
    );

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
        let flip_pos = Vector3::new(
            slot.pos_world[0] as f64,
            slot.pos_world[1] as f64,
            flip_clear_z,
        );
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
            if let Ok(clear) = ctx.verifier.verify_path(
                backend,
                ctx.mem,
                &arc_waypoints,
                crate::swept::ObstacleScope::contact(&excluded),
                ctx.held,
            ) {
                ctx.min_clearance_m = ctx.min_clearance_m.min(clear);
                ctx.execute_verified_path(
                    backend,
                    &arc_waypoints,
                    jaw_hold,
                    &excluded,
                    None,
                    false,
                    ctx.cfg.safety.default_force_limit_n,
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
                )?;
                release_and_settle(ctx, backend, target_key);
                backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
                verify_quarter_turn(ctx, target_key, slot.quat_world, axis, angle)?;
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
    verify_quarter_turn(ctx, target_key, q_before_1, axis, quarter)?;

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
    verify_quarter_turn(ctx, target_key, q_before_2, axis, quarter)?;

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
