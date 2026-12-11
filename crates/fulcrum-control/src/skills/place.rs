//! Verified Place Skill: swept-volume transit + MIHC force-terminated touchdown + clean retract.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use fulcrum_types::{DeltaEventKind, FaultKind, ObjectKey, SafetyFault};
use nalgebra::Vector3;

pub fn execute_place(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_pos: [f32; 3],
    extra_excluded: &[ObjectKey],
) -> Result<(), SafetyFault> {
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;
    // Sync held object pose from robot proprioception before ESDF perception so held voxels stay owned by held.key.
    let fk_cur = backend.forward_kinematics(&backend.state().q);
    let off_local = Vector3::new(
        held.offset_ee_local[0] as f64,
        held.offset_ee_local[1] as f64,
        held.offset_ee_local[2] as f64,
    );
    let held_center_world = fk_cur.ee_pos + fk_cur.ee_rot * off_local;
    if let Some(hslot) = ctx.mem.objects.get_mut(held.key) {
        hslot.pos_world = [
            held_center_world.x as f32,
            held_center_world.y as f32,
            held_center_world.z as f32,
        ];
    }
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let mut excluded = vec![held.key];
    excluded.extend_from_slice(extra_excluded);

    let rot = SkillContext::top_down_rot();
    let ee_offset_world = rot * off_local;
    let hover_h = (held.half_z_m * 2.0 + ctx.cfg.spatial.safety_clearance_m * 4.0)
        .max(ctx.cfg.robot.gripper_finger_length_m as f32) as f64;
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_ee_z = table_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + (ctx.cfg.spatial.safety_clearance_m as f64)
        + 0.003;
    let mut place_vec =
        Vector3::new(target_pos[0] as f64, target_pos[1] as f64, target_pos[2] as f64)
            - ee_offset_world;
    place_vec.z = place_vec.z.max(min_safe_ee_z);
    let hover_vec = place_vec + Vector3::new(0.0, 0.0, hover_h);
    let jaw_hold = held.grip_cmd_width_m;

    // 1. Swept-verified transit to hover above placement spot.
    let t_tr = std::time::Instant::now();
    let sim_tr = backend.state().timestamp_ns;
    let (hover_path, _) = ctx.plan_verified_to_pose(backend, hover_vec, rot, held.key, &excluded)?;
    ctx.execute_verified_path(
        backend,
        &hover_path,
        jaw_hold,
        &excluded,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
        900,
    )?;
    ctx.trace.push_stage(
        "place_transit",
        t_tr.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_tr) / 1_000_000,
    );

    // 2. Compliant vertical descent with MIHC force touchdown reflex.
    let t_dn = std::time::Instant::now();
    let sim_dn = backend.state().timestamp_ns;
    let (desc_path, _) = ctx.plan_verified_to_pose(backend, place_vec, rot, held.key, &excluded)?;
    let _reflex = ctx.execute_verified_path(
        backend,
        &desc_path,
        jaw_hold,
        &excluded,
        None,
        true,
        ctx.cfg.safety.default_force_limit_n,
        600,
    )?;
    ctx.trace.push_stage(
        "place_down",
        t_dn.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_dn) / 1_000_000,
    );

    // 3. Open fingers cleanly (early-exit settle) and update System 2 memory.
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    ctx.settle_gripper(backend, open_w, 35, 120, false);

    ctx.held = None;
    if let Some(slot) = ctx.mem.objects.get_mut(held.key) {
        slot.pos_world = target_pos;
    }

    // 4. Retract cleanly to hover height before releasing `HeldByGripper` mask protection so
    // the open fingers clear the placed object's depth footprint before System 2 re-observes it.
    if let Ok((ret_path, _)) =
        ctx.plan_verified_to_pose(backend, hover_vec, rot, ObjectKey::EMPTY, &excluded)
    {
        let _ = ctx.execute_verified_path(
            backend,
            &ret_path,
            open_w,
            &excluded,
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
            500,
        );
    }

    let now_ns = backend.state().timestamp_ns;
    ctx.mem.objects.set_held(held.key, false, now_ns);
    if let Some(slot) = ctx.mem.objects.get_mut(held.key) {
        slot.pos_world = target_pos;
    }

    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::PlaceSucceeded,
        held.key,
        ObjectKey::EMPTY,
        target_pos,
        0.0,
        FaultKind::None,
    );
    Ok(())
}
