//! Verified Non-Prehensile Push / Slide Skill for objects too wide or heavy to grasp.
//!
//! Plans each push with the quasi-static turning law in `push_dynamics`, watches how the object
//! answers, infers where its hidden weight sits and corrects the next contact. Closed jaws act as
//! the bumper; every arm motion stays swept-verified, and success is measured by perception.

use crate::backend::RobotBackend;
use crate::push_dynamics::{
    Load, Pose2, Push, PushBelief, PushLimits, PushedObject, plan_push, predict,
};
use crate::skills::rearrange::require_free_way;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{DeltaEventKind, FaultKind, ObjectKey, ObjectSlot, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

/// Bounded number of observe / infer / push rounds.
const MAX_ROUNDS: usize = 6;
/// Ranked contacts tried for a clear approach before giving up on a round.
const MAX_CONTACTS_TRIED: usize = 6;
/// Side ratio above which the camera tells the long axis from the short one.
const ELONGATED_RATIO: f32 = 1.3;
/// The first push measures the hidden load, so its turn must be readable: `travel / (2 l)` bounds
/// it below the quarter-turn ambiguity (pi/4) wherever the weight is.
const PROBE_MAX_TURN_RAD: f64 = 0.65;
const MAX_TRAVEL_M: f64 = 0.16;
/// Heading noise of the depth cluster's principal axes.
const YAW_SIGMA_RAD: f64 = 0.06;
/// Gap opened before lifting: wider than the jaws travel sideways when they open.
const BACK_OFF_M: f64 = 0.03;
/// Center measurement noise plus small contact slip.
const DRIFT_SIGMA_M: f64 = 0.010;
const STICK_CONE_RAD: f64 = 0.6;

/// Planar pose with the heading unwrapped to the one nearest `near_yaw`. A box looks the same after
/// half a turn, and a nearly square one after a quarter turn.
fn planar_pose(slot: &ObjectSlot, near_yaw: Option<f64>) -> Pose2 {
    let [w, x, y, z] = slot.quat_world.map(f64::from);
    let raw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    let yaw = near_yaw.map_or(raw, |n| {
        let (a, b) = (slot.half_extents[0], slot.half_extents[1]);
        let period = if a.max(b) > ELONGATED_RATIO * a.min(b) {
            std::f64::consts::PI
        } else {
            std::f64::consts::FRAC_PI_2
        };
        raw + ((n - raw) / period).round() * period
    });
    Pose2 {
        xy: [slot.pos_world[0] as f64, slot.pos_world[1] as f64],
        yaw,
    }
}

/// Push until perception confirms the object at `target_pos`, holding its original heading.
pub fn execute_push(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    target_pos: [f32; 3],
) -> Result<(), SafetyFault> {
    if ctx.held.is_some() {
        return Err(SafetyFault::simple(FaultKind::GripperOccupied));
    }
    if !target_pos.iter().all(|v| v.is_finite()) {
        return Err(SafetyFault::invalid_target(target_key));
    }
    let spatial = ctx.cfg.spatial;
    let tol_m = 2.0 * (spatial.safety_clearance_m + ctx.mem.esdf.quantization_error_m());
    let first = *ctx.mem.objects.require_tracked(
        target_key,
        backend.state().timestamp_ns,
        spatial.tracking_max_age_ns,
    )?;
    let goal_xyz = [target_pos[0], target_pos[1], first.pos_world[2]];
    let mut now = first;
    let mut pose = planar_pose(&first, None);
    let goal = Pose2 {
        xy: [target_pos[0] as f64, target_pos[1] as f64],
        yaw: pose.yaw,
    };
    let half = [first.half_extents[0] as f64, first.half_extents[1] as f64];
    let mut belief = PushBelief::new(half);
    let mut last = SafetyFault::invalid_target(target_key);
    for round in 0..=MAX_ROUNDS {
        let err_m = (pose.xy[0] - goal.xy[0]).hypot(pose.xy[1] - goal.xy[1]);
        if err_m as f32 <= tol_m && round > 0 || err_m < spatial.safety_clearance_m as f64 {
            ctx.mem.deltas.push(
                backend.state().timestamp_ns,
                DeltaEventKind::PushSucceeded,
                target_key,
                ObjectKey::EMPTY,
                [pose.xy[0] as f32, pose.xy[1] as f32, first.pos_world[2]],
                err_m as f32,
                FaultKind::None,
            );
            return Ok(());
        }
        last.link_or_code = 1;
        last.metric_a = err_m as f32;
        last.metric_b = tol_m;
        last.vec_a = [pose.xy[0] as f32, pose.xy[1] as f32, first.pos_world[2]];
        if round == MAX_ROUNDS {
            break;
        }
        // Checked every round: each push turns the object, and people move things meanwhile.
        let here = [now.pos_world[0], now.pos_world[1]];
        require_free_way(ctx, backend, &now, Some(here), goal_xyz)?;
        let limits = PushLimits {
            edge_margin_m: ctx.cfg.robot.gripper_finger_half_thick_m,
            cone_rad: STICK_CONE_RAD,
            max_travel_m: if round == 0 {
                PROBE_MAX_TURN_RAD * 2.0 * belief.mean().friction_len
            } else {
                MAX_TRAVEL_M
            },
        };
        let ranked = plan_push(&belief, pose, goal, &limits);
        let done = push_best(ctx, backend, target_key, pose, &ranked, belief.mean());
        ctx.pushed = None;
        let done = done?;
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        let slot = *ctx.mem.objects.require_observed(
            target_key,
            backend.state().timestamp_ns,
            spatial.tracking_max_age_ns,
        )?;
        let after = planar_pose(&slot, Some(pose.yaw));
        now = slot;
        belief.observe(pose, &done, after, YAW_SIGMA_RAD, DRIFT_SIGMA_M);
        pose = after;
    }
    Err(last)
}

/// Execute the best-ranked push whose approach is clear; returns it with the measured travel.
fn push_best(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    pose: Pose2,
    ranked: &[Push],
    load: Load,
) -> Result<Push, SafetyFault> {
    let mut fault = SafetyFault::invalid_target(target_key);
    let mut tried: Vec<Push> = Vec::new();
    for push in ranked {
        // Neighbouring candidates fail for the same reason: only try clearly different contacts.
        let repeat = tried.iter().any(|t| {
            (t.contact_body[0] - push.contact_body[0])
                .hypot(t.contact_body[1] - push.contact_body[1])
                < 0.02
        });
        if repeat {
            continue;
        }
        match approach(ctx, backend, target_key, pose, push) {
            Ok(rot) => return slide(ctx, backend, target_key, pose, push, rot, load),
            Err(f) if matches!(f.kind, FaultKind::Cancelled | FaultKind::EmergencyStop) => {
                return Err(f);
            }
            Err(f) => fault = f,
        }
        tried.push(*push);
        if tried.len() == MAX_CONTACTS_TRIED {
            break;
        }
    }
    Err(fault)
}

fn contact_world(pose: Pose2, push: &Push) -> [f64; 2] {
    let (s, c) = pose.yaw.sin_cos();
    let [x, y] = push.contact_body;
    [pose.xy[0] + c * x - s * y, pose.xy[1] + s * x + c * y]
}

/// Bumper height: near the center height, but never so low that the pads reach the table and
/// always below the top edge so curved objects are not ridden over.
fn push_height(ctx: &SkillContext<'_>, slot: &ObjectSlot) -> f64 {
    let table_z = ctx.mem.esdf.table_z().unwrap_or(0.0) as f64;
    let min_safe =
        table_z + ctx.cfg.robot.gripper_tip_overhang_m + ctx.cfg.spatial.safety_clearance_m as f64;
    let top_z = (slot.pos_world[2] + slot.half_extents[2]) as f64;
    (slot.pos_world[2] as f64 + 0.005)
        .min(top_z - 0.006)
        .max(min_safe)
}

/// Bring the closed jaws down behind the contact point without touching anything.
fn approach(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    pose: Pose2,
    push: &Push,
) -> Result<nalgebra::Matrix3<f64>, SafetyFault> {
    let slot = *ctx.mem.objects.require_tracked(
        target_key,
        backend.state().timestamp_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let dir = Vector3::new(push.dir_world[0], push.dir_world[1], 0.0);
    // A parallel-jaw bumper is 180-degree symmetric; folding keeps joint 7 off its limits.
    let mut yaw = dir.y.atan2(dir.x);
    if yaw > std::f64::consts::FRAC_PI_2 {
        yaw -= std::f64::consts::PI;
    } else if yaw < -std::f64::consts::FRAC_PI_2 {
        yaw += std::f64::consts::PI;
    }
    let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
    let contact = contact_world(pose, push);
    let standoff = ctx.cfg.robot.gripper_finger_half_thick_m * 2.0
        + ctx.cfg.spatial.safety_clearance_m as f64
        + 0.014;
    let behind = Vector3::new(contact[0], contact[1], 0.0) - dir * standoff;
    let top_z = (slot.pos_world[2] + slot.half_extents[2]) as f64;
    let hover_z = top_z + ctx.cfg.robot.gripper_finger_length_m.max(0.055) + 0.02;
    let closed_w = ctx.cfg.robot.gripper_min_width_m;
    let force_limit = ctx.cfg.safety.default_force_limit_n * 1.4;
    let hover = Vector3::new(behind.x, behind.y, hover_z);
    let (path, _) = ctx.plan_verified_to_pose(backend, hover, rot, target_key, &[])?;
    ctx.execute_verified_path(backend, &path, closed_w, &[], None, false, force_limit)?;
    let low = Vector3::new(behind.x, behind.y, push_height(ctx, &slot));
    let touch = [target_key];
    let (path, _) = ctx.plan_verified_to_pose(backend, low, rot, target_key, &touch)?;
    ctx.execute_verified_path(backend, &path, closed_w, &touch, None, false, force_limit)?;
    Ok(rot)
}

/// Slide along the planned line, lift away and report the travel actually made in contact.
fn slide(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
    pose: Pose2,
    push: &Push,
    rot: nalgebra::Matrix3<f64>,
    load: Load,
) -> Result<Push, SafetyFault> {
    let touch = [target_key];
    let force_limit = ctx.cfg.safety.default_force_limit_n * 1.4;
    let closed_w = ctx.cfg.robot.gripper_min_width_m;
    let dir = Vector3::new(push.dir_world[0], push.dir_world[1], 0.0);
    let start = backend.forward_kinematics(&backend.state().q).ee_pos;
    let contact = contact_world(pose, push);
    // End-effector position at first touch, then at the end of the planned travel.
    let mut at_touch = Vector3::new(contact[0], contact[1], start.z)
        - dir * ctx.cfg.robot.gripper_finger_half_thick_m;
    at_touch.z = start.z;
    let end = at_touch + dir * push.travel_m;
    if let Some(o) = ctx.mem.objects.get(target_key) {
        ctx.pushed = Some(PushedObject {
            key: target_key,
            start: pose,
            push: *push,
            load,
            half: o.half_extents.map(f64::from),
            center_z: o.pos_world[2] as f64,
            touch_xy: [at_touch.x, at_touch.y],
        });
    }
    let t_s = Instant::now();
    let sim_s = backend.state().timestamp_ns;
    let n = (((end - start).norm() / 0.025).ceil() as usize).max(2);
    for s in 1..=n {
        let wp = start + (end - start) * (s as f64 / n as f64);
        // 0.065 m/s keeps the slide quasi-static, which the turning law assumes.
        let step = ctx
            .plan_verified_to_pose(backend, wp, rot, target_key, &touch)
            .and_then(|(path, _)| {
                ctx.execute_verified_path_at_speed(
                    backend,
                    &path,
                    closed_w,
                    &touch,
                    None,
                    false,
                    force_limit,
                    Some(0.065),
                )
            });
        match step {
            Ok(_) => {}
            // The arm has already stopped safely. A shorter push is still a valid measurement, so
            // back off and let the next round re-plan from what the camera sees.
            Err(f) if matches!(f.kind, FaultKind::SweptCollision | FaultKind::MotionStalled) => {
                break;
            }
            Err(f) => return Err(f),
        }
    }
    ctx.trace.push_stage(
        "push_slide",
        t_s.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_s) / 1_000_000,
    );
    let ee = backend.forward_kinematics(&backend.state().q).ee_pos;
    let travel_m = (ee - at_touch).dot(&dir).max(0.0);
    // The object now rests where the measured travel left it, wherever the hand goes next.
    if let Some(p) = &mut ctx.pushed {
        p.start = predict(pose, &Push { travel_m, ..*push }, &load);
        p.push.travel_m = 0.0;
    }
    // Break contact horizontally with the jaws still closed: opening or lifting against the object
    // throws it. Best effort; `retreat_up` below reports an arm that cannot get away.
    let clear = ee - dir * BACK_OFF_M;
    let backed_off = ctx
        .plan_verified_to_pose(backend, clear, rot, target_key, &touch)
        .and_then(|(path, _)| {
            ctx.execute_verified_path(backend, &path, closed_w, &touch, None, false, force_limit)
        });
    if let Err(f) = backed_off {
        if matches!(f.kind, FaultKind::Cancelled | FaultKind::EmergencyStop) {
            return Err(f);
        }
    }
    lift_away(ctx, backend, target_key)?;
    Ok(Push { travel_m, ..*push })
}

/// Lift clear of the object. The hand hides what it just touched, so a frame can briefly show a
/// phantom obstacle at the fingers: the shield stops, and a fresh frame decides again.
fn lift_away(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    target_key: ObjectKey,
) -> Result<(), SafetyFault> {
    const ATTEMPTS: usize = 3;
    let mut result = ctx.retreat_up(backend, &[target_key]);
    for _ in 1..ATTEMPTS {
        match result {
            Err(f) if matches!(f.kind, FaultKind::SweptCollision | FaultKind::MotionStalled) => {}
            done => return done,
        }
        backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
        result = ctx.retreat_up(backend, &[target_key]);
    }
    result
}
