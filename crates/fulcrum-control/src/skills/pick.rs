//! Verified Pick Skill: swept-volume collision check, `SkillCache` force priors,
//! live System 2 disturbance tracking during approach, and MIHC slip verification.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::closing::{Stand, as_held, hand_yaw, moved_on, picture_age_s};
use crate::skills::closing_room::half_width;
use crate::skills::grasp_choice::{Grasp, as_seen, choose_grasp, closing_hand};
use crate::skills::touching::{TOUCH_TRIES, go_near, ran_into_something};
use crate::swept::{DELICATE, HeldVolume};
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, ObjectSlot, SafetyFault};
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

/// Pick with bounded recovery: when an attempt fails on contact/stall/miss AND perception shows
/// the target moved meanwhile (someone nudged it), back off, re-observe and re-plan once. Faults
/// with a static target are returned immediately, so real obstructions still fail fast.
pub fn execute_pick(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
) -> Result<(), SafetyFault> {
    pick_unless(ctx, backend, target_key, requested_mode, |_, _| false)
}

/// The same, but a thing that got lost is not gripped again where it `may_stay`. The first fault is reported then.
pub(crate) fn pick_unless(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
    may_stay: impl FnOnce(&mut SkillContext<'_>, &mut dyn RobotBackend) -> bool,
) -> Result<(), SafetyFault> {
    let now_ns = backend.state().timestamp_ns;
    let before = ctx
        .mem
        .objects
        .require_tracked(target_key, now_ns, ctx.cfg.spatial.tracking_max_age_ns)?
        .pos_world;
    let t_fail = std::time::Instant::now();
    let fault = match pick_feeling(ctx, backend, target_key, requested_mode) {
        Err(f) if ctx.held.is_none() && disturbance_recoverable(f.kind) => f,
        done => return done,
    };
    // Re-perceive BEFORE retreating so any moved target voxels are re-associated with `target_key`
    // (making them an allowed contact object instead of a strict `Unlabeled` blocker during retreat).
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    // Back off; a cancel during the retreat wins, any other retreat problem reports the original.
    match ctx.retreat_up(backend, &[target_key]) {
        Err(f) if f.kind == FaultKind::Cancelled => return Err(f),
        Err(_) => return Err(fault),
        Ok(()) => {}
    }
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let now_ns = backend.state().timestamp_ns;
    let Ok(after) = ctx
        .mem
        .objects
        .require_tracked(target_key, now_ns, ctx.cfg.spatial.tracking_max_age_ns)
        .map(|s| s.pos_world)
    else {
        return Err(fault);
    };
    let moved_m = (0..3)
        .map(|i| (after[i] - before[i]).powi(2))
        .sum::<f32>()
        .sqrt();
    if moved_m <= 1.25 * ctx.cfg.spatial.voxel_size_m || may_stay(ctx, backend) {
        return Err(fault);
    }
    // Keep the first failure visible to the episode log even if the retry succeeds (it may be
    // the arm's own shove rather than a human): the report counts `retry:*` stages.
    ctx.mem.deltas.push(
        now_ns,
        DeltaEventKind::SafetyFaultRaised,
        target_key,
        ObjectKey::EMPTY,
        after,
        moved_m,
        fault.kind,
    );
    ctx.trace.push_stage(
        &format!("retry:{:?}", fault.kind),
        t_fail.elapsed().as_micros() as u64,
        0,
    );
    pick_feeling(ctx, backend, target_key, requested_mode)
}

/// Pick. Where the hand had to go between things, it also leaves gently, whatever went wrong there. If it ran into
/// something, it tries the next roomiest place.
fn pick_feeling(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
) -> Result<(), SafetyFault> {
    let mut tries = 1;
    loop {
        let done = pick_once(ctx, backend, target_key, requested_mode);
        let zone = ctx.touch.take();
        let fault = match done {
            Err(f) if zone.is_some() && ctx.held.is_none() && may_move_on(f.kind) => f,
            done => return done,
        };
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        ctx.touch = zone;
        let out = ctx.back_out(backend, &[target_key]);
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        if out.is_err() || tries == TOUCH_TRIES || !ran_into_something(&fault) {
            return Err(fault);
        }
        tries += 1;
    }
}

/// The fingers are told to close to this share of a thing's width: how far they are kept from it is how hard they press.
/// Held softly, a can chattered between the fingers and slid out as the hand went up, three times in a row. So only a
/// delicate thing is held like that.
const SQUEEZE: f64 = 0.5;
const SQUEEZE_SOFTLY: f64 = 0.72;

fn squeeze_of(fragility: f32) -> f64 {
    if fragility >= DELICATE {
        SQUEEZE_SOFTLY
    } else {
        SQUEEZE
    }
}

/// What the fingers are told while they hold a thing that stopped them at `stopped_m`. A thing that turned out thinner
/// than it looked would be held too loosely with `told_m`.
fn holding_width(told_m: f64, stopped_m: f64, squeeze: f64, least_m: f64) -> f64 {
    told_m.min(squeeze * stopped_m).max(least_m)
}

/// Whether the robot may still move by itself after this fault.
pub(crate) fn may_move_on(kind: FaultKind) -> bool {
    !matches!(kind, FaultKind::Cancelled | FaultKind::EmergencyStop)
}

/// Let go of a thing whose lift failed. After a stop nothing moves any more, the jaws neither: the thing stays held.
fn abandon_unless_stopped(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    fault: &SafetyFault,
) {
    if may_move_on(fault.kind) {
        ctx.abandon_payload(backend);
    }
}

fn disturbance_recoverable(kind: FaultKind) -> bool {
    matches!(
        kind,
        FaultKind::MotionStalled
            | FaultKind::SweptCollision
            | FaultKind::ForceLimitExceeded
            | FaultKind::GripperEmpty
            | FaultKind::SlipDetected
    )
}

fn pick_once(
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
    let aligned =
        crate::skills::rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
    pick_with_rot(ctx, backend, target_key, requested_mode, aligned, true)
}

/// Pick with the hand turned as given. The leave to brush against things ends with it.
pub fn execute_pick_with_rot(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
    rot: nalgebra::Matrix3<f64>,
    allow_yaw_alternatives: bool,
) -> Result<(), SafetyFault> {
    let done = pick_with_rot(
        ctx,
        backend,
        target_key,
        requested_mode,
        rot,
        allow_yaw_alternatives,
    );
    ctx.touch = None;
    done
}

/// Leaves `ctx.touch` set if the hand had to go between things; the caller ends it.
fn pick_with_rot(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    requested_mode: GraspMode,
    rot: nalgebra::Matrix3<f64>,
    allow_yaw_alternatives: bool,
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

    let grasp = choose_grasp(
        ctx,
        backend,
        &slot,
        requested_mode,
        rot,
        allow_yaw_alternatives,
    )?;
    let Grasp {
        pose,
        side,
        beside,
        thin,
        fixed_angle,
        touch,
        ..
    } = grasp;
    let GraspPose {
        grasp_width,
        use_rim_grasp,
        skill,
        approach_clear,
        base_rot,
        grasp_pos,
        mut pre_pos,
        ..
    } = pose;
    let excluded = [target_key];
    let rim_offset_xy = pose.rim_offset_xy + Vector3::new(side.x, side.y, 0.0);

    // If default grasp yaw clips a neighbor with open fingers, try a 90° wrist-yaw grasp
    // (still strictly swept-CCD verified — zero unsafe fallback!).
    let yaw90_rot =
        crate::skills::rotate_around_axis(base_rot, Vector3::z(), std::f64::consts::FRAC_PI_2);
    let yaw90_rot = roomier_half_turn(ctx, backend, grasp_pos, yaw90_rot);
    let alt_width = (2.0 * slot.half_extents[0].max(slot.half_extents[1])) as f64;
    // Callers that mandate a wrist frame (e.g. flips that need the palm aligned with the flip axis)
    // disable the antipodal yaw alternatives.
    let can_try_yaw90 = !fixed_angle
        && allow_yaw_alternatives
        && !use_rim_grasp
        && alt_width <= ctx.cfg.robot.gripper_max_width_m;
    // Grasp selection as search: rank the antipodal yaw candidates by the certified clearance of
    // their grasp configuration (fingers may touch only the target) and try the best first.
    let room = |ctx: &mut SkillContext<'_>, rot: &nalgebra::Matrix3<f64>| {
        let half = grasp.half_width(&slot, rot);
        ctx.grasp_room(backend, (grasp_pos, *rot), (&slot, half))
    };
    let (base_rot, yaw90_rot) = if can_try_yaw90 && room(ctx, &yaw90_rot) > room(ctx, &base_rot) {
        (yaw90_rot, base_rot)
    } else {
        (base_rot, yaw90_rot)
    };

    let mut chosen_rot = base_rot;
    let (pre_path, _) = match ctx.plan_verified_to_pose(backend, pre_pos, base_rot, target_key, &[])
    {
        Ok(p) => p,
        Err(first_err) if can_try_yaw90 => {
            match ctx.plan_verified_to_pose(backend, pre_pos, yaw90_rot, target_key, &[]) {
                Ok(p90) => {
                    chosen_rot = yaw90_rot;
                    p90
                }
                Err(_) => return Err(first_err),
            }
        }
        Err(e) if touch.is_some() => {
            pre_pos = higher_start(ctx, backend, pre_pos, base_rot, target_key).ok_or(e)?;
            ctx.plan_verified_to_pose(backend, pre_pos, base_rot, target_key, &[])?
        }
        Err(e) => return Err(e),
    };

    // 1. Verified pre-grasp approach (returns BlockedBy(blocker) if clutter blocks all yaws!).
    let t_pre = std::time::Instant::now();
    let sim_pre = backend.state().timestamp_ns;
    let open_w = ctx.cfg.robot.gripper_max_width_m;
    let height = pre_pos.z - f64::from(slot.pos_world[2]);
    let over = Vector3::new(rim_offset_xy.x, rim_offset_xy.y, height);
    ctx.execute_verified_path(
        backend,
        &pre_path,
        open_w,
        &[],
        Some((target_key, over)),
        false,
        ctx.cfg.safety.default_force_limit_n,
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
    let live_grasp = pose.usual_place(&live_slot) + side;
    let grasp_z_above_center = (live_grasp.z - live_slot.pos_world[2] as f64).max(0.0);
    // From here on the hand is among the neighbours.
    ctx.touch = touch;
    if touch.is_some() {
        ctx.note_felt(live_grasp, &chosen_rot);
        go_near(ctx, backend, live_grasp, pre_pos.z, chosen_rot, open_w)?;
    }
    let desc_path = match ctx.plan_down(backend, live_grasp, chosen_rot, target_key, &excluded) {
        Ok(p) => p,
        Err(first_err) if can_try_yaw90 && chosen_rot == base_rot => {
            // Rotate wrist 90° at pre_pos so open fingers clear side neighbor during descent!
            let (rot_path, _) = ctx
                .plan_verified_to_pose(backend, pre_pos, yaw90_rot, target_key, &[])
                .map_err(|_| first_err)?;
            ctx.execute_verified_path(
                backend,
                &rot_path,
                open_w,
                &[],
                Some((target_key, over)),
                false,
                ctx.cfg.safety.default_force_limit_n,
            )?;
            chosen_rot = yaw90_rot;
            ctx.plan_down(backend, live_grasp, chosen_rot, target_key, &excluded)
                .map_err(|_| first_err)?
        }
        Err(e) => return Err(e),
    };
    let off = Vector3::new(rim_offset_xy.x, rim_offset_xy.y, grasp_z_above_center);
    let half = grasp.half_width(&live_slot, &chosen_rot);
    ctx.require_closing_room((live_grasp, chosen_rot), (&live_slot, half))?;
    ctx.execute_verified_path(
        backend,
        &desc_path,
        open_w,
        &excluded,
        Some((target_key, off)),
        false,
        ctx.cfg.safety.default_force_limit_n,
    )?;
    ctx.trace.push_stage(
        "pick_desc",
        t_desc.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_desc) / 1_000_000,
    );

    // 3. Close gripper compliantly (early-exit settle once jaws grip) and verify engagement.
    let t_grip = std::time::Instant::now();
    let sim_grip = backend.state().timestamp_ns;
    let squeeze = squeeze_of(slot.fragility);
    let close_w = if thin {
        ctx.cfg.robot.gripper_min_width_m.max(0.004)
    } else {
        (grasp_width * squeeze).max(ctx.cfg.robot.gripper_min_width_m)
    };
    let stand = match ctx.mem.objects.get(target_key) {
        Some(thing) => {
            let age_s = picture_age_s(ctx.mem, backend.state().timestamp_ns);
            Stand::beside(thing, off, age_s)
        }
        None => Stand::here(backend),
    };
    let closed = ctx.move_jaws(backend, close_w, stand, &excluded);
    ctx.trace.push_stage(
        "pick_close",
        t_grip.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_grip) / 1_000_000,
    );

    if let Err(fault) = closed {
        if may_move_on(fault.kind) {
            ctx.let_go(backend, open_w, &excluded);
        }
        return Err(fault);
    }

    let post_jaw = backend.state().jaw_width_m;
    // Empty jaws reach `close_w`; an object stalls them measurably wider. The measured held width
    // is latched as the reference, and the slip threshold is the max-margin midpoint between the
    // two (gripper-agnostic: no assumption that the jaw reading equals the object width).
    let jaw_noise_m = ctx.cfg.safety.slip_jaw_collapse_m;
    let (holds_object, empty_jaw_m) = if thin {
        (post_jaw >= jaw_noise_m * 0.5, jaw_noise_m * 0.5)
    } else {
        (post_jaw > close_w + jaw_noise_m, 0.5 * (close_w + post_jaw))
    };
    if !holds_object {
        let mut fault = SafetyFault::simple(FaultKind::GripperEmpty);
        fault.subject = target_key;
        fault.metric_a = post_jaw as f32;
        fault.metric_b = empty_jaw_m as f32;
        if !use_rim_grasp && !thin {
            let fk = backend.forward_kinematics(&backend.state().q);
            let hand = closing_hand(ctx, fk.ee_pos, &fk.ee_rot);
            ctx.mem.grasps.found_nothing(as_seen(&live_slot), &hand);
        }
        ctx.let_go(backend, open_w, &excluded);
        return Err(fault);
    }
    ctx.mem.grasps.forget(target_key);
    let least_m = ctx.cfg.robot.gripper_min_width_m;
    let hold_w = holding_width(close_w, post_jaw, squeeze, least_m);

    // 4. Register held volume with exact EE-local center offset (handles both center & rim grasps!).
    let fk_grasp = backend.forward_kinematics(&backend.state().q);
    let live_slot = match ctx.mem.objects.get(target_key) {
        Some(last) => moved_on(
            &live_slot,
            last,
            picture_age_s(ctx.mem, backend.state().timestamp_ns),
        ),
        None => live_slot,
    };
    let live_slot = if use_rim_grasp || thin {
        live_slot
    } else {
        as_held(
            &live_slot,
            fk_grasp.ee_pos,
            fk_grasp.ee_rot,
            beside,
            post_jaw,
        )
    };
    let world_center_off = Vector3::new(
        live_slot.pos_world[0] as f64 - fk_grasp.ee_pos.x,
        live_slot.pos_world[1] as f64 - fk_grasp.ee_pos.y,
        live_slot.pos_world[2] as f64 - fk_grasp.ee_pos.z,
    );
    let local_off = fk_grasp.ee_rot.transpose() * world_center_off;
    let q_ee = nalgebra::UnitQuaternion::from_matrix(&fk_grasp.ee_rot);
    let q_obj = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
        live_slot.quat_world[0] as f64,
        live_slot.quat_world[1] as f64,
        live_slot.quat_world[2] as f64,
        live_slot.quat_world[3] as f64,
    ));
    let q_rel = q_ee.inverse() * q_obj;
    let obj_rad = live_slot.half_extents[0].max(live_slot.half_extents[1]);
    ctx.held = Some(HeldVolume {
        key: target_key,
        radius_m: obj_rad,
        half_z_m: live_slot.half_extents[2],
        half_extents_local: live_slot.half_extents,
        grip_cmd_width_m: hold_w,
        empty_jaw_m,
        offset_ee_local: [local_off.x as f32, local_off.y as f32, local_off.z as f32],
        quat_ee_local: [
            q_rel.w as f32,
            q_rel.i as f32,
            q_rel.j as f32,
            q_rel.k as f32,
        ],
    });
    ctx.mem
        .objects
        .set_held(target_key, true, backend.state().timestamp_ns);
    ctx.hangs_m = crate::skills::hanging::unseen_below(
        ctx.mem.objects.active_slots(),
        &live_slot,
        ctx.mem.esdf.table_z().unwrap_or(0.0),
        ctx.cfg.spatial.voxel_size_m,
    );
    ctx.mem.doubts.forget_under(&live_slot);
    let pads = fk_grasp.ee_rot.column(0);
    ctx.mem
        .eye_bias
        .gripped(target_key, [pads.x, pads.y], hand_yaw(&fk_grasp.ee_rot));
    ctx.claim_payload_voxels(backend);

    // The payload still touches whatever it rests on, so that object is a contact until it is clear.
    let lift_contact: Vec<ObjectKey> = std::iter::once(target_key)
        .chain(support_of(ctx.mem.objects.active_slots(), &live_slot))
        .collect();
    let t_lift = std::time::Instant::now();
    let sim_lift = backend.state().timestamp_ns;
    if let Some(zone) = ctx.touch.take()
        && let Err(fault) = ctx.rise_out_of(backend, zone, hold_w, &lift_contact)
    {
        ctx.touch = Some(zone);
        abandon_unless_stopped(ctx, backend, &fault);
        return Err(fault);
    }
    // Lift high enough above BOTH the object top and the clamped grasp height so thin objects
    // (`saucer`, `plate`) cleanly clear their support by >= 55 mm.
    let lift_z = (live_top_z + approach_clear).max(live_grasp.z + approach_clear.max(0.055));
    let lift_z = lift_z + ctx.hangs_m;
    // Straight up from where the hand is: it may have moved over to the thing while it closed.
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    let lift_pos = Vector3::new(fk_grasp.ee_pos.x, fk_grasp.ee_pos.y, lift_z.max(hand.z));
    let (lift_path, _) =
        match ctx.plan_verified_to_pose(backend, lift_pos, chosen_rot, target_key, &lift_contact) {
            Ok(p) => p,
            Err(fault) => {
                abandon_unless_stopped(ctx, backend, &fault);
                return Err(fault);
            }
        };
    if let Err(fault) = ctx.execute_verified_path(
        backend,
        &lift_path,
        hold_w,
        &lift_contact,
        None,
        false,
        ctx.cfg.safety.default_force_limit_n,
    ) {
        abandon_unless_stopped(ctx, backend, &fault);
        if fault.kind == FaultKind::SlipDetected {
            ctx.mem.skills.record_slip(
                target_key.class_hash,
                ctx.cfg.safety.default_force_limit_n as f32,
                ctx.cfg.spatial.safety_clearance_m,
            );
        }
        return Err(fault);
    }
    // Honest post-lift grasp verification: if jaws collapsed after lift completed, never report
    // silent success.
    let post_lift_jaw = backend.state().jaw_width_m;
    if empty_jaw_m > 0.0 && post_lift_jaw <= empty_jaw_m {
        ctx.abandon_payload(backend);
        ctx.mem.skills.record_slip(
            target_key.class_hash,
            ctx.cfg.safety.default_force_limit_n as f32,
            ctx.cfg.spatial.safety_clearance_m,
        );
        let mut fault = SafetyFault::simple(FaultKind::SlipDetected);
        fault.subject = target_key;
        fault.metric_a = post_lift_jaw as f32;
        fault.metric_b = empty_jaw_m as f32;
        return Err(fault);
    }
    ctx.see_what_hangs(backend);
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

/// How much higher the hand starts when its neighbours tower over the thing (m).
const HIGHER_M: [f64; 3] = [0.03, 0.06, 0.09];

/// The lowest place above `pre_pos` that is free of everything.
fn higher_start(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    pre_pos: Vector3<f64>,
    rot: nalgebra::Matrix3<f64>,
    target_key: ObjectKey,
) -> Option<Vector3<f64>> {
    HIGHER_M
        .map(|up| pre_pos + Vector3::new(0.0, 0.0, up))
        .into_iter()
        .find(|at| {
            ctx.plan_verified_to_pose(backend, *at, rot, target_key, &[])
                .is_ok()
        })
}

/// Largest share of the object's half-size, and distance (m), the fingers may grip off-center.
const MAX_SIDE_SHARE: f64 = 0.5;
const MAX_SIDE_M: f64 = 0.011;

/// Heights above the usual grasp tried when the hand does not fit lower down (m).
const RAISES_M: [f64; 3] = [0.0, 0.010, 0.020];
/// The grasp point stays at least this far below the object's top (m).
pub(crate) const MIN_GRIP_DEPTH_M: f64 = 0.008;
/// Joint room (rad) below which the wrist takes the equivalent half-turned grasp if that has more.
const TIGHT_JOINT_RAD: f64 = 0.15;

/// Smallest distance of any joint to its limits at the pose, or `None` if it cannot be reached.
fn joint_room(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    pos: Vector3<f64>,
    rot: nalgebra::Matrix3<f64>,
) -> Option<f64> {
    let tol = ctx.cfg.spatial.safety_clearance_m as f64 * 0.5;
    let rot_tol = ctx.cfg.motion.ik_rot_tol_rad;
    let q0 = backend.state().q;
    let q = ctx
        .planner
        .solve_target_config(backend, &q0, pos, rot, tol, rot_tol)
        .ok()?;
    let spec = backend.spec();
    let room = q
        .iter()
        .zip(spec.q_min.iter().zip(&spec.q_max))
        .map(|(q, (lo, hi))| (q - lo).min(hi - q));
    Some(room.fold(f64::INFINITY, f64::min))
}

/// Two jaws grip the same after half a turn of the wrist. Take that turn when `rot` would hold a
/// joint against its stop, where the arm cannot follow its path.
pub(crate) fn roomier_half_turn(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    pos: Vector3<f64>,
    rot: nalgebra::Matrix3<f64>,
) -> nalgebra::Matrix3<f64> {
    let room = joint_room(ctx, backend, pos, rot);
    if room.is_some_and(|r| r >= TIGHT_JOINT_RAD) {
        return rot;
    }
    let turned = crate::skills::rotate_around_axis(rot, Vector3::z(), std::f64::consts::PI);
    if joint_room(ctx, backend, pos, turned) > room {
        turned
    } else {
        rot
    }
}

/// Wrist frame and shift for a top grasp next to a neighbour. The usual centered grasp is kept when
/// the hand fits there. Otherwise the fingers move along the faces they squeeze, turn a quarter, or
/// grip higher, to wherever the certified clearance is largest. The lowest height that fits wins.
pub fn clear_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    rot: nalgebra::Matrix3<f64>,
    grasp_pos: Vector3<f64>,
) -> (nalgebra::Matrix3<f64>, Vector3<f64>) {
    let quarter = crate::skills::rotate_around_axis(rot, Vector3::z(), std::f64::consts::FRAC_PI_2);
    let (a, b) = (
        slot.half_extents[0].min(slot.half_extents[1]) as f64,
        slot.half_extents[0].max(slot.half_extents[1]) as f64,
    );
    // `rot` closes the jaws across the narrow side, so the faces it squeezes run along the wide one.
    let rot = roomier_half_turn(ctx, backend, grasp_pos, rot);
    let mut frames = vec![(rot, b)];
    if 2.0 * b <= ctx.cfg.robot.gripper_max_width_m {
        frames.push((roomier_half_turn(ctx, backend, grasp_pos, quarter), a));
    }
    let mut margin = |rot, shift| {
        ctx.grasp_room(
            backend,
            (grasp_pos + shift, rot),
            (slot, half_width(slot, &rot)),
        )
    };
    let centered = frames
        .iter()
        .find(|&&(r, _)| margin(r, Vector3::zeros()) >= 0.0);
    if let Some(&(r, _)) = centered {
        return (r, Vector3::zeros());
    }
    let top_z = (slot.pos_world[2] + slot.half_extents[2]) as f64;
    let max_raise = (top_z - MIN_GRIP_DEPTH_M - grasp_pos.z).max(0.0);
    for up in RAISES_M.map(|u| u.min(max_raise)) {
        let best = frames
            .iter()
            .flat_map(|&(r, along)| {
                let m = (MAX_SIDE_SHARE * along).min(MAX_SIDE_M);
                // Jaws open along the hand's y axis; its x axis runs along the squeezed faces.
                [0.0, -m, -0.5 * m, 0.5 * m, m]
                    .map(|s| (r, r.column(0) * s + Vector3::new(0.0, 0.0, up)))
            })
            .map(|(r, shift)| (margin(r, shift), r, shift))
            .filter(|(m, _, _)| *m >= 0.0)
            .max_by(|x, y| x.0.total_cmp(&y.0));
        if let Some((_, r, shift)) = best {
            return (r, shift);
        }
    }
    (rot, Vector3::zeros())
}

/// Largest height error (m) between an object's underside and the top it rests on.
const SUPPORT_GAP_M: f32 = 0.015;

/// The known object that `slot` rests on, if it is not on the table.
pub(crate) fn support_of(slots: &[ObjectSlot], slot: &ObjectSlot) -> Option<ObjectKey> {
    let bottom = slot.pos_world[2] - slot.half_extents[2];
    slots
        .iter()
        .filter(|s| s.key != slot.key)
        .find(|s| {
            let top = s.pos_world[2] + s.half_extents[2];
            let d = (s.pos_world[0] - slot.pos_world[0]).hypot(s.pos_world[1] - slot.pos_world[1]);
            (top - bottom).abs() < SUPPORT_GAP_M && d < s.half_extents[0].hypot(s.half_extents[1])
        })
        .map(|s| s.key)
}

/// Geometry of one planned grasp (shared by `pick` and feasibility dry-runs such as `carry`).
#[derive(Clone, Copy, Debug)]
pub struct GraspPose {
    pub grasp_width: f64,
    pub use_rim_grasp: bool,
    pub skill: fulcrum_types::SkillEntry,
    pub max_insert: f64,
    pub min_safe_ee_z: f64,
    pub approach_clear: f64,
    pub rim_offset_xy: Vector3<f64>,
    pub base_rot: nalgebra::Matrix3<f64>,
    pub grasp_pos: Vector3<f64>,
    pub pre_pos: Vector3<f64>,
}

impl GraspPose {
    /// Where the hand holds the object as it lies now, without any sideways shift.
    pub fn usual_place(&self, slot: &ObjectSlot) -> Vector3<f64> {
        let [x, y, z] =
            [0, 1, 2].map(|i| (slot.pos_world[i] + self.skill.local_grasp_offset[i]) as f64);
        let top = (slot.pos_world[2] + slot.half_extents[2]) as f64;
        let height = if self.use_rim_grasp {
            top - RIM_DEPTH_M
        } else {
            z.max(top - self.max_insert)
        };
        Vector3::new(x, y, height.max(self.min_safe_ee_z)) + self.rim_offset_xy
    }

    pub(crate) fn moved(self, rot: nalgebra::Matrix3<f64>, by: Vector3<f64>) -> Self {
        Self {
            base_rot: rot,
            grasp_pos: self.grasp_pos + by,
            pre_pos: self.pre_pos + by,
            ..self
        }
    }
}

/// Lowest hand height for a thing that seems to rest on another one. The distance `clear` kept to that one never
/// lifts the hand off the thing itself: often only the top is in view, and where the underside is remains a guess.
/// The swept check still refuses a grasp that would really hit the support.
fn lowest_over_support(clear: f64, top: f64, floor: f64) -> f64 {
    clear.min(top - MIN_GRIP_DEPTH_M).max(floor)
}

/// How far below its top a rim is held (m).
const RIM_DEPTH_M: f64 = 0.022;

/// Compute the grasp and pre-grasp poses for `slot` under `requested_mode` and wrist frame `rot`.
pub fn plan_grasp_pose(
    ctx: &mut SkillContext<'_>,
    slot: &fulcrum_types::ObjectSlot,
    target_key: ObjectKey,
    requested_mode: GraspMode,
    rot: nalgebra::Matrix3<f64>,
) -> Result<GraspPose, SafetyFault> {
    let grasp_width = (2.0 * slot.half_extents[0].min(slot.half_extents[1])) as f64;
    let use_rim_grasp = (requested_mode == GraspMode::RimGrasp || slot.is_container != 0)
        && grasp_width > ctx.cfg.robot.gripper_max_width_m;
    if !use_rim_grasp && grasp_width > ctx.cfg.robot.gripper_max_width_m {
        return Err(SafetyFault::unreachable(10, slot.pos_world));
    }

    // Consult object-centric SkillCache[class_hash] for local offset & learned grip force.
    let default_force =
        (ctx.cfg.safety.default_force_limit_n as f32) * (1.0 - 0.5 * slot.fragility);
    let skill = *ctx.mem.skills.get_or_init(
        target_key.class_hash,
        default_force,
        ctx.cfg.spatial.safety_clearance_m,
    );
    let max_insert = if slot.is_container != 0 {
        0.52 * ctx.cfg.robot.gripper_finger_length_m
    } else if grasp_width > 0.70 * ctx.cfg.robot.gripper_max_width_m {
        // Objects nearly as wide as the open jaw leave < 1.2 cm side clearance per finger: stay
        // strictly within the straight rubber pad depth so tapered upper finger housings don't snag the rim.
        (0.42 * ctx.cfg.robot.gripper_finger_length_m).min(0.022)
    } else {
        0.65 * ctx.cfg.robot.gripper_finger_length_m
    };
    // The fingertips must clear whatever the object rests on. Fingers may graze the table, but an
    // object underneath (stacked) is an obstacle, so it gets the full certified clearance.
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let bottom_z = slot.pos_world[2] as f64 - slot.half_extents[2] as f64;
    let on_object = bottom_z > table_z + ctx.cfg.spatial.voxel_size_m as f64;
    let table_floor_z = table_z.max(bottom_z);
    let top_z = slot.pos_world[2] as f64 + slot.half_extents[2] as f64;
    let support_clear_z = table_floor_z
        + ctx.cfg.robot.gripper_tip_overhang_m
        + 1.5 * ctx.cfg.spatial.safety_clearance_m as f64;
    let min_safe_ee_z = if on_object {
        // Clearance is certified from capsule surfaces against quantized strict voxels of the
        // supporting object, so include finger radius + voxel quantization + PD tracking cushion.
        let finger_radius = ctx
            .cfg
            .robot
            .link_capsules
            .iter()
            .filter(|c| c.is_finger != 0)
            .map(|c| c.radius_m as f64)
            .fold(0.0, f64::max);
        let clear =
            support_clear_z + finger_radius + 0.75 * ctx.cfg.spatial.voxel_size_m as f64 + 0.004;
        let floor = table_z + ctx.cfg.robot.gripper_tip_overhang_m + 0.005;
        lowest_over_support(clear, top_z, floor)
    } else {
        support_clear_z.min(
            (top_z - 0.35 * slot.half_extents[2] as f64)
                .max(table_floor_z + ctx.cfg.robot.gripper_tip_overhang_m + 0.005),
        )
    };
    let approach_clear =
        (skill.approach_clearance_m as f64).max(ctx.cfg.robot.gripper_finger_length_m * 0.9);

    // For wide open containers (bowls, mugs > jaw width), grasp the robot-facing rim wall so
    // one finger enters the interior while the other grips the exterior.
    let (rim_offset_xy, base_rot) = if use_rim_grasp {
        let mut dir = Vector3::new(
            -(slot.pos_world[0] as f64),
            -(slot.pos_world[1] as f64),
            0.0,
        );
        if dir.norm() < 1e-4 {
            dir = Vector3::new(-1.0, 0.0, 0.0);
        } else {
            dir /= dir.norm();
        }
        let radius = (slot.half_extents[0].max(slot.half_extents[1]) as f64 - 0.012).max(0.015);
        // Align gripper Y jaw opening along radial `dir` so fingers straddle the rim wall.
        let rim_yaw = dir.y.atan2(dir.x) - std::f64::consts::FRAC_PI_2;
        let rim_rot =
            crate::skills::rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), rim_yaw);
        (dir * radius, rim_rot)
    } else {
        (Vector3::zeros(), rot)
    };

    let mut pose = GraspPose {
        grasp_width,
        use_rim_grasp,
        skill,
        max_insert,
        min_safe_ee_z,
        approach_clear,
        rim_offset_xy,
        base_rot,
        grasp_pos: Vector3::zeros(),
        pre_pos: Vector3::zeros(),
    };
    pose.grasp_pos = pose.usual_place(slot);
    pose.pre_pos = Vector3::new(pose.grasp_pos.x, pose.grasp_pos.y, top_z + approach_clear);
    Ok(pose)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plug 712 looked 4 mm too wide and slid out of the fingers.
    #[test]
    fn a_thing_thinner_than_it_looked_is_held_as_firmly() {
        let told = SQUEEZE * 0.032;
        assert!((holding_width(told, 0.028, SQUEEZE, 0.0) - SQUEEZE * 0.028).abs() < 1e-9);
        assert_eq!(holding_width(told, 0.040, SQUEEZE, 0.0), told);
        assert_eq!(holding_width(0.004, 0.003, SQUEEZE, 0.004), 0.004);
    }

    #[test]
    fn an_egg_is_held_more_softly_than_a_can() {
        assert!(squeeze_of(0.8) > squeeze_of(0.2));
    }

    const FLOOR: f64 = 0.015;

    #[test]
    fn a_thing_of_which_only_the_top_is_seen_is_gripped_below_its_top() {
        let hand = lowest_over_support(0.084, 0.050, FLOOR);
        assert!((hand - (0.050 - MIN_GRIP_DEPTH_M)).abs() < 1e-9);
    }

    #[test]
    fn a_tall_thing_on_another_keeps_its_distance_to_it() {
        assert_eq!(lowest_over_support(0.084, 0.100, FLOOR), 0.084);
    }

    #[test]
    fn the_finger_tips_stay_off_the_table() {
        assert_eq!(lowest_over_support(0.030, 0.012, FLOOR), FLOOR);
    }
}
