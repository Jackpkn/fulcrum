//! Verified Compliant Articulated Pull Skill (Drawers / Sliding Doors at ANY unknown yaw!).
//!
//! Aligns gripper cleanly to the handle's live orientation, grasps compliantly, and pulls in
//! short force-monitored segments while adapting the pull vector online to actual measured
//! rail motion (handles rotated drawers without fighting lateral rail constraints).

use crate::backend::RobotBackend;
use crate::skills::pick::object_grasp_yaw_rad;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, ObjectKey, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

pub fn execute_pull_articulated(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    handle_key: ObjectKey,
    pull_axis_hint: [f32; 3],
    pull_distance_m: f32,
) -> Result<(), SafetyFault> {
    if ctx.held.is_some() {
        return Err(SafetyFault::simple(FaultKind::GripperOccupied));
    }
    let dist_goal = if pull_distance_m > 0.01 {
        (pull_distance_m as f64).min(0.35)
    } else {
        0.12
    };

    let now_ns = backend.state().timestamp_ns;
    let slot = *ctx.mem.objects.require_tracked(
        handle_key,
        now_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;

    // Determine initial pull direction from caller hint or handle's local -Y front normal.
    let mut pull_dir = Vector3::new(pull_axis_hint[0] as f64, pull_axis_hint[1] as f64, 0.0);
    if pull_dir.norm() < 1e-4 {
        let front = fulcrum_memory::rotate_vec_by_quat(slot.quat_world, [0.0, -1.0, 0.0]);
        pull_dir = Vector3::new(front[0] as f64, front[1] as f64, 0.0);
    }
    if pull_dir.norm() < 1e-4 {
        pull_dir = Vector3::new(0.0, -1.0, 0.0);
    } else {
        pull_dir = pull_dir.normalize();
    }

    // Align gripper yaw perpendicular to the handle's long bar (handles arbitrary drawer yaw!).
    let yaw = object_grasp_yaw_rad(slot.quat_world, slot.half_extents);
    let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
    let grasp_width = (2.0 * slot.half_extents[0].min(slot.half_extents[1])) as f64;
    if grasp_width > ctx.cfg.robot.gripper_max_width_m {
        return Err(SafetyFault::unreachable(11, slot.pos_world));
    }

    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_ee_z = table_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + 1.3 * ctx.cfg.spatial.safety_clearance_m as f64;
    let grasp_pos = Vector3::new(
        slot.pos_world[0] as f64,
        slot.pos_world[1] as f64,
        (slot.pos_world[2] as f64).max(min_safe_ee_z),
    );
    let hover_pos = grasp_pos + Vector3::new(0.0, 0.0, ctx.cfg.robot.gripper_finger_length_m + 0.055);
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    let close_w = (grasp_width * 0.65).max(ctx.cfg.robot.gripper_min_width_m);
    let excluded = [handle_key];

    // 1. Swept-verified approach & grasp onto handle.
    let t_pull = Instant::now();
    let sim_pull = backend.state().timestamp_ns;
    let (pre_path, _) = ctx.plan_verified_to_pose(backend, hover_pos, rot, handle_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &pre_path,
        open_w,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        900,
    )?;
    let (desc_path, _) = ctx.plan_verified_to_pose(backend, grasp_pos, rot, handle_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &desc_path,
        open_w,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        600,
    )?;
    ctx.settle_gripper(backend, close_w, 50, 140, false);

    // 2. Compliant adaptive pull along unknown rail axis: observe real EE motion to refine pull_dir!
    let start_ee = backend.forward_kinematics(&backend.state().q).ee_pos;
    let step_len = 0.030_f64;
    let n_steps = ((dist_goal / step_len).ceil() as usize).max(1);
    let mut pulled_m = 0.0_f64;

    for s in 0..n_steps {
        let cur_ee = backend.forward_kinematics(&backend.state().q).ee_pos;
        let disp = Vector3::new(cur_ee.x - start_ee.x, cur_ee.y - start_ee.y, 0.0);
        if s > 0 && disp.norm() > 0.012 {
            // Online slide-axis identification from actual constrained motion!
            let est = disp.normalize();
            pull_dir = (pull_dir * 0.30 + est * 0.70).normalize();
        }
        let rem = (dist_goal - disp.norm()).max(0.0);
        if rem < 0.008 {
            pulled_m = disp.norm();
            break;
        }
        let step_d = rem.min(step_len);
        let next_pos = Vector3::new(
            cur_ee.x + pull_dir.x * step_d,
            cur_ee.y + pull_dir.y * step_d,
            grasp_pos.z,
        );
        let q_cur = backend.state().q;
        let q_next = ctx.planner.solve_target_config(
            backend,
            &q_cur,
            next_pos,
            rot,
            0.006,
            0.08,
        )?;
        let seg = vec![q_cur, q_next];
        if let Err(fault) = ctx.execute_verified_path(
            backend,
            &seg,
            close_w,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
            450,
        ) {
            ctx.settle_gripper(backend, open_w, 35, 90, false);
            return Err(fault);
        }
        let after_ee = backend.forward_kinematics(&backend.state().q).ee_pos;
        pulled_m = (after_ee.x - start_ee.x).hypot(after_ee.y - start_ee.y);
    }

    // 3. Release handle cleanly and retract upward.
    ctx.settle_gripper(backend, open_w, 35, 100, true);
    let cur_ee = backend.forward_kinematics(&backend.state().q).ee_pos;
    let ret_pos = Vector3::new(cur_ee.x, cur_ee.y, hover_pos.z);
    if let Ok((ret_path, _)) =
        ctx.plan_verified_to_pose(backend, ret_pos, rot, ObjectKey::EMPTY, &excluded)
    {
        let _ = ctx.execute_verified_path(
            backend,
            &ret_path,
            open_w,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
            600,
        );
    }
    ctx.trace.push_stage(
        "pull_articulated",
        t_pull.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_pull) / 1_000_000,
    );
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::PullSucceeded,
        handle_key,
        ObjectKey::EMPTY,
        [cur_ee.x as f32, cur_ee.y as f32, cur_ee.z as f32],
        pulled_m as f32,
        FaultKind::None,
    );
    Ok(())
}
