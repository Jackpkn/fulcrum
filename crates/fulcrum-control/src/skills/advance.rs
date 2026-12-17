//! Torque-Sensed Contact-Aware Skills: `press` & `insert` (Robota-RSI Sec 4.3 `advance`,
//! upgraded from position-lag detection to Fulcrum's 1 kHz Generalized Momentum Observer).
//!
//! - `execute_press`: approaches a button, switch, or lever along `-press_axis` with closed-finger
//!   probe, advances compliantly at 0.10 m/s until measured contact force reaches `target_force_n`
//!   (or stroke completes), holds briefly to actuate, and retracts cleanly.
//! - `execute_insert`: picks `source` (if not held), aligns coaxially over `receptacle`, descends
//!   compliantly at 0.10 m/s under 1 kHz MomentumObserver touchdown detection, releases once seated,
//!   and retracts straight up.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::pick::execute_pick;
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

/// Compliant contact-terminated button / switch press using 1 kHz MomentumObserver force sensing.
pub fn execute_press(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    press_axis: [f32; 3],
    target_force_n: f32,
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

    let ax_raw = Vector3::new(
        press_axis[0] as f64,
        press_axis[1] as f64,
        press_axis[2] as f64,
    );
    let axis = if ax_raw.norm() > 1e-4 {
        ax_raw.normalize()
    } else {
        Vector3::new(0.0, 0.0, -1.0)
    };
    let force_stop_n = (target_force_n as f64).clamp(2.5, 16.0);
    let top_z = slot.pos_world[2] as f64 + slot.half_extents[2] as f64;
    let surface_pt = Vector3::new(
        slot.pos_world[0] as f64 - axis.x * (slot.half_extents[0] as f64),
        slot.pos_world[1] as f64 - axis.y * (slot.half_extents[1] as f64),
        if axis.z < -0.5 {
            top_z
        } else {
            slot.pos_world[2] as f64
        },
    );
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_z = table_z + ctx.cfg.robot.gripper_tip_overhang_m + 0.008;

    let approach_pt = Vector3::new(
        surface_pt.x - axis.x * 0.055,
        surface_pt.y - axis.y * 0.055,
        (surface_pt.z - axis.z * 0.055).max(min_safe_z + 0.03),
    );
    let press_end = Vector3::new(
        surface_pt.x + axis.x * 0.028,
        surface_pt.y + axis.y * 0.028,
        (surface_pt.z + axis.z * 0.028).max(min_safe_z),
    );
    let rot = SkillContext::top_down_rot();
    let closed_w = ctx.cfg.robot.gripper_min_width_m;
    let excluded = [target_key];

    let t_p = Instant::now();
    let sim_p = backend.state().timestamp_ns;

    // 1. Move closed-finger probe to pre-contact approach pose.
    let (ap_path, _) = ctx.plan_verified_to_pose(backend, approach_pt, rot, target_key, &[])?;
    ctx.execute_verified_path(
        backend,
        &ap_path,
        closed_w,
        &[],
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;

    // 2. Compliant 0.10 m/s advance until MomentumObserver registers contact touchdown/force!
    let (pr_path, _) = ctx.plan_verified_to_pose(backend, press_end, rot, target_key, &excluded)?;
    let _reflex = ctx.execute_verified_path_at_speed(
        backend,
        &pr_path,
        closed_w,
        &excluded,
        None,
        true, // stop cleanly on upward/opposing contact!
        force_stop_n.max(ctx.cfg.safety.default_force_limit_n),
        Some(0.10),
    )?;

    // 3. Brief 120 ms hold so mechanical switches / buttons settle cleanly.
    let q_hold = backend.state().q;
    for _ in 0..120 {
        let (st, _, _, h) = backend.live_kin_and_dyn();
        let tau = crate::fabric::GeometricFabricController::safe_hold_torque(
            &ctx.cfg.robot,
            &h,
            &q_hold,
            &st.q,
            &st.qdot,
        );
        backend.step_torque(&tau, closed_w);
    }

    // 4. Retract back to approach pose cleanly.
    if let Ok((ret_path, _)) =
        ctx.plan_verified_to_pose(backend, approach_pt, rot, ObjectKey::EMPTY, &excluded)
    {
        let _ = ctx.execute_verified_path(
            backend,
            &ret_path,
            ctx.cfg.robot.gripper_max_width_m,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
        );
    }

    ctx.trace.push_stage(
        "press_contact",
        t_p.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_p) / 1_000_000,
    );
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::PressSucceeded,
        target_key,
        ObjectKey::EMPTY,
        slot.pos_world,
        ctx.peak_force_n,
        FaultKind::None,
    );
    Ok(())
}

/// Coaxial compliant insertion (`source` into `receptacle`) with 1 kHz touchdown seating.
pub fn execute_insert(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    source_key: ObjectKey,
    receptacle_key: ObjectKey,
) -> Result<(), SafetyFault> {
    if source_key == receptacle_key {
        return Err(SafetyFault::invalid_target(source_key));
    }
    if ctx.held.map(|h| h.key) != Some(source_key) {
        execute_pick(ctx, backend, source_key, GraspMode::TopPinch)?;
    }
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;

    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let rec = *ctx.mem.objects.require_tracked(
        receptacle_key,
        backend.state().timestamp_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let src_hz = ctx
        .mem
        .objects
        .get(source_key)
        .map(|s| s.half_extents[2] as f64)
        .unwrap_or(held.half_z_m as f64);

    let rec_top_z = rec.pos_world[2] as f64 + rec.half_extents[2] as f64;
    let rec_bot_z = (rec.pos_world[2] as f64 - rec.half_extents[2] as f64).max(0.0);
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_z = table_z + ctx.cfg.robot.gripper_tip_overhang_m + 0.008;

    let align_pos = Vector3::new(
        rec.pos_world[0] as f64,
        rec.pos_world[1] as f64,
        rec_top_z + src_hz * 2.0 + 0.045,
    );
    let seat_pos = Vector3::new(
        rec.pos_world[0] as f64,
        rec.pos_world[1] as f64,
        (rec_bot_z + src_hz + 0.005).max(min_safe_z),
    );
    let rot = SkillContext::top_down_rot();
    let jaw_hold = held.grip_cmd_width_m;
    let excluded = [source_key, receptacle_key];

    let t_ins = Instant::now();
    let sim_ins = backend.state().timestamp_ns;

    // 1. Align coaxially above receptacle opening.
    let (al_path, _) = ctx.plan_verified_to_pose(backend, align_pos, rot, source_key, &[])?;
    ctx.execute_verified_path(
        backend,
        &al_path,
        jaw_hold,
        &[],
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;

    // 2. Compliant low-velocity coaxial descent until 1 kHz MomentumObserver detects seating.
    let (dn_path, _) = ctx.plan_verified_to_pose(backend, seat_pos, rot, source_key, &excluded)?;
    let _reflex = ctx.execute_verified_path_at_speed(
        backend,
        &dn_path,
        jaw_hold,
        &excluded,
        None,
        true,
        ctx.cfg.safety.default_force_limit_n,
        Some(0.10),
    )?;

    // A contact reflex can terminate the approach on the rim. Check the
    // measured wrist before opening so recovery can keep the object held.
    let actual = backend.forward_kinematics(&backend.state().q).ee_pos;
    let error = actual - seat_pos;
    let lateral_limit = 0.5 * f64::from(rec.half_extents[0].min(rec.half_extents[1]));
    if !error.iter().all(|x| x.is_finite())
        || error.x.hypot(error.y) > lateral_limit
        || actual.z > rec_top_z + src_hz + 0.005
    {
        return Err(SafetyFault::simple(FaultKind::MotionStalled));
    }

    // 3. Open fingers cleanly once seated and retract straight up.
    let q_seat = backend.state().q;
    for _ in 0..160 {
        let (st, _, _, h) = backend.live_kin_and_dyn();
        let tau = crate::fabric::GeometricFabricController::safe_hold_torque(
            &ctx.cfg.robot,
            &h,
            &q_seat,
            &st.q,
            &st.qdot,
        );
        backend.step_torque(&tau, ctx.cfg.robot.gripper_max_width_m);
    }
    ctx.held = None;
    if let Some(s) = ctx.mem.objects.get_mut(source_key) {
        s.visibility = fulcrum_types::VisibilityState::Visible as u8;
    }

    if let Ok((ret_path, _)) =
        ctx.plan_verified_to_pose(backend, align_pos, rot, ObjectKey::EMPTY, &excluded)
    {
        let _ = ctx.execute_verified_path(
            backend,
            &ret_path,
            ctx.cfg.robot.gripper_max_width_m,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
        );
    }

    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    ctx.trace.push_stage(
        "insert_seat",
        t_ins.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_ins) / 1_000_000,
    );
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::InsertSucceeded,
        source_key,
        receptacle_key,
        rec.pos_world,
        ctx.peak_force_n,
        FaultKind::None,
    );
    Ok(())
}
