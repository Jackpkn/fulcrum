//! Verified Place Skill: swept-volume transit + MIHC force-terminated touchdown + clean retract.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::pick::may_move_on;
use crate::skills::touching::put_between;
use crate::swept::HeldVolume;
use fulcrum_types::{DeltaEventKind, FaultKind, ObjectKey, SafetyFault};
use nalgebra::Vector3;

/// Hand height at which the payload passes over every known object near the straight line from the
/// hand to `goal`, or `None` if nothing is in the way.
fn clear_transit_z(
    ctx: &SkillContext<'_>,
    held: &HeldVolume,
    start: Vector3<f64>,
    goal: Vector3<f64>,
    ignore: &[ObjectKey],
) -> Option<f64> {
    let clearance = ctx.cfg.spatial.safety_clearance_m as f64;
    let line = (goal - start).xy();
    let len2 = line.norm_squared().max(1e-9);
    let tallest = ctx
        .mem
        .objects
        .active_slots()
        .iter()
        .filter(|s| !ignore.contains(&s.key))
        .filter(|s| {
            let p = Vector3::new(s.pos_world[0] as f64, s.pos_world[1] as f64, 0.0);
            let t = ((p - start).xy().dot(&line) / len2).clamp(0.0, 1.0);
            let gap = ((p - start).xy() - line * t).norm();
            let reach = (s.half_extents[0].hypot(s.half_extents[1]) + held.radius_m) as f64;
            gap < reach + 4.0 * clearance
        })
        .map(|s| (s.pos_world[2] + s.half_extents[2]) as f64)
        .fold(f64::MIN, f64::max);
    // The payload hangs below the hand by its grasp offset (tool z points down) plus half its height.
    let hang = held.offset_ee_local[2] as f64 + held.half_z_m as f64;
    (tallest > f64::MIN).then(|| tallest + hang + 6.0 * clearance)
}

/// Raise the payload over everything on the way and bring it above `goal` at that height.
/// Best effort: if a leg cannot be planned the caller's direct verified path is still used.
fn cross_over(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    held: &HeldVolume,
    goal: Vector3<f64>,
    rot: nalgebra::Matrix3<f64>,
    ignore: &[ObjectKey],
) -> Result<(), SafetyFault> {
    let fk = backend.forward_kinematics(&backend.state().q);
    let Some(z) = clear_transit_z(ctx, held, fk.ee_pos, goal, ignore) else {
        return Ok(());
    };
    if z <= fk.ee_pos.z.min(goal.z) {
        return Ok(());
    }
    let up = Vector3::new(fk.ee_pos.x, fk.ee_pos.y, z.max(fk.ee_pos.z));
    let over = Vector3::new(goal.x, goal.y, z.max(goal.z));
    for (pos, r) in [(up, fk.ee_rot), (over, rot)] {
        let Ok((path, _)) = ctx.plan_verified_to_pose(backend, pos, r, held.key, &[]) else {
            return Ok(());
        };
        ctx.execute_verified_path(
            backend,
            &path,
            held.grip_cmd_width_m,
            &[],
            None,
            false,
            ctx.cfg.safety.default_force_limit_n,
        )?;
    }
    Ok(())
}

pub fn execute_place(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_pos: [f32; 3],
    extra_excluded: &[ObjectKey],
) -> Result<(), SafetyFault> {
    let open = ctx.cfg.robot.gripper_max_width_m;
    let let_go = LetGo { yaw: 0.0, open };
    execute_place_turned(ctx, backend, target_pos, let_go, extra_excluded)
}

/// Go down until the thing stands on something. Fails if that is higher than it should be: it is not let go there.
pub(crate) fn lower(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    to: Vector3<f64>,
    rot: nalgebra::Matrix3<f64>,
    held: &HeldVolume,
    contact: &[ObjectKey],
) -> Result<(), SafetyFault> {
    let path = ctx.plan_down(backend, to, rot, held.key, contact)?;
    let force_limit = ctx.cfg.safety.default_force_limit_n;
    let jaw = held.grip_cmd_width_m;
    ctx.execute_verified_path(backend, &path, jaw, contact, None, true, force_limit)?;
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    if hand.z - to.z <= TOO_HIGH_M + ctx.hangs_m {
        return Ok(());
    }
    let mut fault = SafetyFault::simple(FaultKind::MotionStalled);
    fault.subject = held.key;
    fault.link_or_code = STANDS_TOO_HIGH;
    fault.metric_a = (hand.z - to.z) as f32;
    fault.metric_b = TOO_HIGH_M as f32;
    Err(fault)
}

/// Stopped this much too high, a thing stands on its neighbour or on a wall and not where it should (m). Heights are
/// known to about half of this.
const TOO_HIGH_M: f64 = 0.015;
/// Fault code for that.
const STANDS_TOO_HIGH: u32 = 30;

/// Whether `lower` says that the held thing came down on something else. An arm that stalled at its 30th waypoint has the
/// same code, but nobody's name on it.
fn stands_too_high(fault: &SafetyFault, held: ObjectKey) -> bool {
    fault.kind == FaultKind::MotionStalled
        && fault.link_or_code == STANDS_TOO_HIGH
        && fault.subject == held
}

/// How the hand lets go: its turn about the vertical (rad) and how far it opens (m).
#[derive(Clone, Copy, Debug)]
pub struct LetGo {
    pub yaw: f64,
    pub open: f64,
}

/// Where there is no room to set the thing down with the usual distances, it is done by touch.
pub fn execute_place_turned(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_pos: [f32; 3],
    let_go: LetGo,
    extra_excluded: &[ObjectKey],
) -> Result<(), SafetyFault> {
    let done = place_turned(ctx, backend, target_pos, let_go, extra_excluded);
    ctx.touch = None;
    done
}

fn place_turned(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_pos: [f32; 3],
    let_go: LetGo,
    extra_excluded: &[ObjectKey],
) -> Result<(), SafetyFault> {
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;
    let off_local = Vector3::new(
        held.offset_ee_local[0] as f64,
        held.offset_ee_local[1] as f64,
        held.offset_ee_local[2] as f64,
    );
    // Sync held object position & orientation from robot proprioception before ESDF perception,
    // then re-claim any unowned edge voxels inside the held volume so the payload does not appear
    // as a strict obstacle against itself during transit/touchdown.
    ctx.sync_held_slot_pose(backend);
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    ctx.claim_payload_voxels(backend);
    let mut excluded = vec![held.key];
    excluded.extend_from_slice(extra_excluded);

    let rot =
        crate::skills::rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), let_go.yaw);
    let ee_offset_world = rot * off_local;
    let hover_h = (held.half_z_m * 2.0 + ctx.cfg.spatial.safety_clearance_m * 4.0)
        .max(ctx.cfg.robot.gripper_finger_length_m as f32) as f64
        + ctx.hangs_m;
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe_ee_z = table_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + (ctx.cfg.spatial.safety_clearance_m as f64)
        + 0.003;
    // A thing that turned out taller than whoever chose the place thought still stands on the table.
    let height = f64::from(target_pos[2]).max(table_z + f64::from(held.half_z_m));
    let mut place_vec =
        Vector3::new(target_pos[0] as f64, target_pos[1] as f64, height) - ee_offset_world;
    place_vec.z = place_vec.z.max(min_safe_ee_z);
    let hover_vec = place_vec + Vector3::new(0.0, 0.0, hover_h);
    let jaw_hold = held.grip_cmd_width_m;

    // 1. Swept-verified transit to hover above placement spot.
    let t_tr = std::time::Instant::now();
    let sim_tr = backend.state().timestamp_ns;
    cross_over(ctx, backend, &held, hover_vec, rot, &excluded)?;
    let (hover_path, _) = ctx.plan_verified_to_pose(backend, hover_vec, rot, held.key, &[])?;
    ctx.execute_verified_path(
        backend,
        &hover_path,
        jaw_hold,
        &[],
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;
    ctx.trace.push_stage(
        "place_transit",
        t_tr.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_tr) / 1_000_000,
    );

    // 2. Compliant vertical descent with MIHC force touchdown reflex.
    let t_dn = std::time::Instant::now();
    let sim_dn = backend.state().timestamp_ns;
    let shift = match lower(ctx, backend, place_vec, rot, &held, &excluded) {
        Ok(()) => Vector3::zeros(),
        Err(f) if f.kind == FaultKind::SweptCollision || stands_too_high(&f, held.key) => {
            put_between(ctx, backend, place_vec, hover_vec.z, rot, &held)
                .map_err(|felt| felt.unwrap_or(f))?
        }
        Err(f) => return Err(f),
    };
    let hover_vec = hover_vec + shift;
    let target_pos = [
        target_pos[0] + shift.x as f32,
        target_pos[1] + shift.y as f32,
        target_pos[2],
    ];
    ctx.trace.push_stage(
        "place_down",
        t_dn.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_dn) / 1_000_000,
    );

    // 3. Open fingers cleanly (early-exit settle) and update System 2 memory.
    let open_w = let_go.open;
    ctx.note_release(backend);
    ctx.settle_gripper(backend, open_w, 35, 120, false);

    ctx.held = None;
    if let Some(slot) = ctx.mem.objects.get_mut(held.key) {
        slot.pos_world = target_pos;
    }

    // 4. Retract to hover height before releasing `HeldByGripper` mask protection so the open
    // fingers clear the placed object's depth footprint before System 2 re-observes it. Fallback:
    // straight-up retreat. If both fail the object is down but the arm is parked against it, and
    // the next command would start in contact, so the failure is reported, never swallowed.
    let t_ret = std::time::Instant::now();
    let force_limit = ctx.cfg.safety.default_force_limit_n;
    let risen = match ctx.touch.take() {
        Some(zone) => ctx.rise_out_of(backend, zone, open_w, &excluded),
        None => Ok(()),
    };
    let retract = risen
        .and_then(|()| {
            ctx.plan_verified_to_pose(backend, hover_vec, rot, ObjectKey::EMPTY, &excluded)
        })
        .and_then(|(path, _)| {
            ctx.execute_verified_path(backend, &path, open_w, &excluded, None, false, force_limit)
                .map(|_| ())
        })
        .or_else(|f| match f.kind {
            kind if !may_move_on(kind) => Err(f),
            _ => ctx.back_out(backend, &excluded),
        });
    ctx.trace
        .push_stage("place_retract", t_ret.elapsed().as_micros() as u64, 0);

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
    retract
}
