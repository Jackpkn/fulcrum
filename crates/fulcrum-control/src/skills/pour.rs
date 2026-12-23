//! Verified SO(3) Liquid / Particle Pour Skill.
//!
//! Picks a container (if not already held), positions its lip cleanly over the live target
//! container's rim (re-read from System 2 so human target moves are tracked automatically!),
//! aligns the wide gripper palm along the pour axis, tilts smoothly under swept-CCD + force
//! monitoring, holds while liquid transfers, and returns upright cleanly.

use crate::backend::RobotBackend;
use crate::skills::pick::execute_pick;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

pub fn execute_pour(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    source_key: ObjectKey,
    target_key: ObjectKey,
    pour_angle_rad: f32,
) -> Result<(), SafetyFault> {
    if source_key == target_key {
        return Err(SafetyFault::invalid_target(source_key));
    }
    let tilt_mag = if pour_angle_rad.abs() > 0.25 {
        pour_angle_rad.abs().min(106.0_f32.to_radians()) as f64
    } else {
        104.0_f64.to_radians()
    };

    let now_ns = backend.state().timestamp_ns;
    let src_init = *ctx.mem.objects.require_tracked(
        source_key,
        now_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let _ =
        ctx.mem
            .objects
            .require_tracked(target_key, now_ns, ctx.cfg.spatial.tracking_max_age_ns)?;

    if ctx.held.map(|h| h.key) != Some(source_key) {
        execute_pick(ctx, backend, source_key, GraspMode::RimGrasp)?;
    }
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;

    // Re-read live target container pose right before pouring (tracks live human bowl movement!).
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let tgt = *ctx.mem.objects.require_tracked(
        target_key,
        backend.state().timestamp_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let before = backend.receiver_quantity(tgt.pos_world, tgt.half_extents);
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let tgt_top_z = tgt.pos_world[2] as f64 + tgt.half_extents[2] as f64;
    let src_h = (src_init.half_extents[2] as f64) * 2.0;
    // Account for auto-derived wrist_length_m dropping below ee_tip whenever pour_angle > 90 deg!
    let wrist_drop = if tilt_mag > std::f64::consts::FRAC_PI_2 {
        ctx.cfg.robot.wrist_length_m * (tilt_mag - std::f64::consts::FRAC_PI_2).sin()
            + ctx.cfg.robot.gripper_palm_radius_m * 2.0
    } else {
        0.0
    };
    let pour_z = (tgt_top_z + src_h + 2.0 * (ctx.cfg.spatial.safety_clearance_m as f64) + 0.015)
        .max(table_z + wrist_drop + 0.045);

    // Select a kinematically reachable, swept-verified horizontal pour azimuth around the bowl
    // (zero hardcoded pour direction: works for any bowl location anywhere in the workspace!).
    let radial_yaw = (tgt.pos_world[1] as f64).atan2(tgt.pos_world[0] as f64);
    let candidate_phis = [
        0.0_f64,
        radial_yaw,
        radial_yaw + std::f64::consts::FRAC_PI_2,
        radial_yaw - std::f64::consts::FRAC_PI_2,
        radial_yaw + std::f64::consts::PI,
    ];
    let q_cur = backend.state().q;
    let jaw_hold = held.grip_cmd_width_m;
    let excluded = [source_key, target_key];

    let mut chosen: Option<(Vector3<f64>, nalgebra::Matrix3<f64>, Vector3<f64>)> = None;
    let mut last_err = SafetyFault::simple(FaultKind::UnreachablePose);
    for phi in candidate_phis {
        let pour_dir = Vector3::new(phi.cos(), phi.sin(), 0.0);
        let pour_axis = Vector3::new(-phi.sin(), phi.cos(), 0.0);
        let base_rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), phi);
        let lip_offset = src_init.half_extents[2] as f64 * 1.15;
        let cand_pos = Vector3::new(
            tgt.pos_world[0] as f64 - pour_dir.x * lip_offset,
            tgt.pos_world[1] as f64 - pour_dir.y * lip_offset,
            pour_z,
        );
        // Verify full upright + final tilted IK reachability before committing to this pour side.
        match ctx
            .planner
            .solve_target_config(backend, &q_cur, cand_pos, base_rot, 0.008, 0.08)
        {
            Ok(q_up) => {
                let rot_end = rotate_around_axis(base_rot, pour_axis, tilt_mag);
                match ctx
                    .planner
                    .solve_target_config(backend, &q_up, cand_pos, rot_end, 0.008, 0.08)
                {
                    Ok(q_end) => {
                        if ctx
                            .verifier
                            .verify_path(
                                backend,
                                ctx.mem,
                                &[q_up, q_end],
                                crate::swept::ObstacleScope::contact(&excluded),
                                ctx.held,
                            )
                            .is_ok()
                        {
                            chosen = Some((cand_pos, base_rot, pour_axis));
                            break;
                        }
                    }
                    Err(e) => last_err = e,
                }
            }
            Err(e) => last_err = e,
        }
    }
    let (pour_pos, base_rot, pour_axis) = chosen.ok_or(last_err)?;

    // 1. Swept-verified transit above target container rim.
    let t_tr = Instant::now();
    let sim_tr = backend.state().timestamp_ns;
    let (tr_path, _) =
        ctx.plan_verified_to_pose(backend, pour_pos, base_rot, source_key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &tr_path,
        jaw_hold,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;
    ctx.trace.push_stage(
        "pour_transit",
        t_tr.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_tr) / 1_000_000,
    );

    // 2. Smooth 3-step SO(3) tilt over target rim (keeps wide palm horizontal & angular inertia gentle!).
    let t_tilt = Instant::now();
    let sim_tilt = backend.state().timestamp_ns;
    for frac in [0.35_f64, 0.70, 1.0] {
        let rot_k = rotate_around_axis(base_rot, pour_axis, frac * tilt_mag);
        let (pk, _) = ctx.plan_verified_to_pose(backend, pour_pos, rot_k, source_key, &excluded)?;
        ctx.execute_verified_path(
            backend,
            &pk,
            jaw_hold,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
        )?;
    }

    // 3. Hold poured angle while liquid transfers into target bowl (publishing live 60 FPS state).
    let q_pour = backend.state().q;
    for step in 0..550 {
        let (st, _, _, h) = backend.live_kin_and_dyn();
        let tau = crate::fabric::GeometricFabricController::safe_hold_torque(
            &ctx.cfg.robot,
            &h,
            &q_pour,
            &st.q,
            &st.qdot,
        );
        ctx.drive(backend, &tau, &st.qdot, jaw_hold);
        if step % 16 == 0 {
            ctx.publish_telemetry(
                backend,
                fulcrum_types::ControllerMode::Executing,
                Vector3::zeros(),
                SafetyFault::NONE,
            );
        }
    }

    // 4. Smoothly rotate back upright in 2 gentle steps.
    for frac in [0.45_f64, 0.0] {
        let rot_k = rotate_around_axis(base_rot, pour_axis, frac * tilt_mag);
        let (p_back, _) =
            ctx.plan_verified_to_pose(backend, pour_pos, rot_k, source_key, &excluded)?;
        ctx.execute_verified_path(
            backend,
            &p_back,
            jaw_hold,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
        )?;
    }
    ctx.trace.push_stage(
        "pour_tilt",
        t_tilt.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_tilt) / 1_000_000,
    );

    if let Some(initial) = before {
        let final_amount = backend.receiver_quantity(tgt.pos_world, tgt.half_extents);
        if !initial.is_finite() || !final_amount.is_some_and(|v| v.is_finite() && v > initial) {
            return Err(SafetyFault::simple(FaultKind::TrackingLost));
        }
    }

    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::PourSucceeded,
        source_key,
        target_key,
        tgt.pos_world,
        tilt_mag as f32,
        FaultKind::None,
    );
    Ok(())
}
