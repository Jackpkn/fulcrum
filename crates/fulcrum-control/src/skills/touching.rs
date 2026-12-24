//! Working where there is no room to avoid touching.
//!
//! Between things that stand close together the usual distance cannot be kept. The hand then goes to the roomiest
//! place, slowly and with little force, and fingers and payload may brush against what stands there: a loose thing
//! gives way, a fixed one is felt. What stops the hand is remembered, and another place is tried. How close each part
//! of the robot may come is decided in `swept::TouchZone`.

use crate::backend::RobotBackend;
use crate::planner::IkQuery;
use crate::skills::grasp_choice::{Grasp, held_part, seen_holds};
use crate::skills::pick::{GraspPose, object_grasp_yaw_rad, plan_grasp_pose, roomier_half_turn};
use crate::skills::place::lower;
use crate::skills::{SkillContext, rotate_around_axis};
use crate::swept::{HeldVolume, ObstacleSet, TouchZone};
use fulcrum_types::{FaultKind, GraspMode, ObjectKey, ObjectSlot, SafetyFault};
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Speed of a motion that may touch (m/s): with no room to spare, and with `EASY_ROOM_M` of it. The arm is heavy, so
/// what it runs into feels its speed before any sensor does.
const TIGHT_M_S: f64 = 0.02;
const EASY_M_S: f64 = 0.05;
const EASY_ROOM_M: f64 = 0.007;
/// The force at which such a motion stops (N).
const TOUCH_FORCE_N: f64 = 8.0;
/// How far around the goal things may be touched: the hand's housing reaches this far (m).
const ZONE_M: f32 = 0.16;
/// Places tried in one pick before giving up.
pub(crate) const TOUCH_TRIES: usize = 3;
/// More room than this over the least one is not worth a worse grasp (m).
const PLENTY_M: f32 = 0.014;
/// A grasp this near to one that ran into something would run into it again.
const SAME_PLACE_M: f64 = 0.007;
const SAME_ANGLE_RAD: f64 = 0.25;
/// Shifts tried along the squeezed faces (share of their half length) and across them (m).
const ALONG: [f64; 5] = [0.0, -0.3, 0.3, -0.6, 0.6];
const ACROSS_M: [f64; 3] = [0.0, -0.008, 0.008];
const RAISES_M: [f64; 4] = [0.0, 0.010, 0.020, 0.030];
/// The fingers keep this much air to the thing on both sides together when the hand is shifted (m).
const SLACK_M: f64 = 0.008;
/// How far below the thing's top the grasp point stays (m). The pads reach on for almost two centimetres, so even at
/// the top they still hold it.
const LEAST_DEPTH_M: f64 = 0.0;

/// Places round the wanted one for setting a thing down between others (m).
const SHIFTS_M: [f64; 5] = [0.0, -0.006, 0.006, -0.012, 0.012];
/// A grasp at which the hand ran into something.
#[derive(Clone, Copy, Debug)]
pub struct Felt {
    pub at: Vector3<f64>,
    pub yaw: f64,
}

impl Felt {
    fn covers(&self, at: Vector3<f64>, yaw: f64) -> bool {
        // Half a turn of a two-finger hand changes nothing.
        let turn = (yaw - self.yaw + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
        (at - self.at).norm() < SAME_PLACE_M && turn.abs() < SAME_ANGLE_RAD
    }
}

/// Where the hand may touch while it works on `slot`.
pub(crate) fn zone_of(slot: &ObjectSlot) -> TouchZone {
    TouchZone {
        at: [slot.pos_world[0], slot.pos_world[1]],
        reach_m: ZONE_M,
        room_m: 0.0,
    }
}

fn speed_with(room_m: f32) -> f64 {
    let ease = (f64::from(room_m) / EASY_ROOM_M).clamp(0.0, 1.0);
    TIGHT_M_S + (EASY_M_S - TIGHT_M_S) * ease
}

fn yaw_of(rot: &Matrix3<f64>) -> f64 {
    rot[(1, 0)].atan2(rot[(0, 0)])
}

/// Whether a fault says that something stood in the way.
pub(crate) fn ran_into_something(fault: &SafetyFault) -> bool {
    matches!(
        fault.kind,
        FaultKind::ForceLimitExceeded | FaultKind::MotionStalled | FaultKind::SweptCollision
    )
}

struct Try {
    grasp: Grasp,
    raised_m: f64,
}

/// The roomiest grasp of the thing at which the fingers do no more than brush its neighbours.
pub(crate) fn tight_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    mode: GraspMode,
    rot: Matrix3<f64>,
) -> Option<Grasp> {
    let zone = zone_of(slot);
    let before = ctx.touch.replace(zone);
    let mut tries = on_the_surface(ctx, slot, mode);
    if tries.is_empty() {
        tries = on_the_box(ctx, slot, mode, rot);
    }
    let scope_of = [slot.key];
    let obs = ObstacleSet::from_memory(ctx.mem, ctx.scope(&scope_of), ctx.held);
    let mut best: Option<(f32, f32, Grasp)> = None;
    for t in tries {
        let p = t.grasp.pose;
        let turned = roomier_half_turn(ctx, backend, p.grasp_pos, p.base_rot);
        let yaw = yaw_of(&turned);
        if ctx.felt.iter().any(|f| f.covers(p.grasp_pos, yaw)) {
            continue;
        }
        let room = ctx.margin_among(backend, p.grasp_pos, turned, &obs);
        // A lower grip is a firmer one: a centimetre of depth is worth two millimetres of room.
        let score = room.min(PLENTY_M) - 0.2 * t.raised_m as f32;
        if room >= 0.0 && best.as_ref().is_none_or(|b| score > b.0) {
            let pose = p.moved(turned, Vector3::zeros());
            best = Some((score, room, Grasp { pose, ..t.grasp }));
        }
    }
    ctx.touch = before;
    best.map(|(_, room_m, g)| Grasp {
        touch: Some(TouchZone { room_m, ..zone }),
        ..g
    })
}

fn on_the_surface(ctx: &mut SkillContext<'_>, slot: &ObjectSlot, mode: GraspMode) -> Vec<Try> {
    let mut tries = Vec::new();
    for (hold, thin) in seen_holds(ctx, slot) {
        let part = held_part(slot, &hold);
        let yaw = object_grasp_yaw_rad(part.quat_world, part.half_extents);
        let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
        let Ok(pose) = plan_grasp_pose(ctx, &part, slot.key, mode, rot) else {
            continue;
        };
        for (up, pose) in raised(&pose, &part) {
            let side = pose.grasp_pos - pose.usual_place(slot);
            tries.push(Try {
                raised_m: up,
                grasp: Grasp {
                    pose,
                    side,
                    beside: Vector3::new(side.x, side.y, side.z - up),
                    thin,
                    fixed_angle: true,
                    touch: None,
                },
            });
        }
    }
    tries
}

fn on_the_box(
    ctx: &mut SkillContext<'_>,
    slot: &ObjectSlot,
    mode: GraspMode,
    rot: Matrix3<f64>,
) -> Vec<Try> {
    let Ok(pose) = plan_grasp_pose(ctx, slot, slot.key, mode, rot) else {
        return Vec::new();
    };
    if pose.use_rim_grasp {
        return Vec::new();
    }
    let half = [slot.half_extents[0], slot.half_extents[1]].map(f64::from);
    let (narrow, wide) = (half[0].min(half[1]), half[0].max(half[1]));
    let quarter = rotate_around_axis(pose.base_rot, Vector3::z(), FRAC_PI_2);
    let widest = ctx.cfg.robot.gripper_max_width_m;
    let mut tries = Vec::new();
    for (rot, along, across) in [(pose.base_rot, wide, narrow), (quarter, narrow, wide)] {
        let slack = 0.5 * (widest - SLACK_M) - across;
        if slack < 0.0 {
            continue;
        }
        for (a, b) in ALONG
            .iter()
            .flat_map(|a| ACROSS_M.iter().map(move |b| (a, b)))
        {
            let shift = rot.column(0) * (a * along) + rot.column(1) * b.clamp(-slack, slack);
            for (up, p) in raised(&pose.moved(rot, shift), slot) {
                tries.push(Try {
                    raised_m: up,
                    grasp: Grasp {
                        pose: p,
                        side: shift + Vector3::new(0.0, 0.0, up),
                        beside: Vector3::zeros(),
                        thin: false,
                        fixed_angle: true,
                        touch: None,
                    },
                });
            }
        }
    }
    tries
}

/// The same grasp at growing heights, as long as the fingers still hold the thing.
fn raised(pose: &GraspPose, part: &ObjectSlot) -> Vec<(f64, GraspPose)> {
    let top = f64::from(part.pos_world[2] + part.half_extents[2]);
    let most = (top - LEAST_DEPTH_M - pose.grasp_pos.z).max(0.0);
    let mut ups = RAISES_M.map(|u| u.min(most)).to_vec();
    ups.dedup();
    let lift = |up| pose.moved(pose.base_rot, Vector3::new(0.0, 0.0, up));
    ups.into_iter().map(|up| (up, lift(up))).collect()
}

/// Set the held thing down where the usual distances cannot be kept: at the roomiest place near `to`, by touch.
/// `above` is the height at which the hand moves freely. A thing that is stopped too high stands on something else; it
/// is not let go there, but lifted and tried beside.
/// Returns how far from `to` it went down, or what stopped it (`None` if there is no place at all).
pub(crate) fn put_between(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    to: Vector3<f64>,
    above: f64,
    rot: Matrix3<f64>,
    held: &HeldVolume,
) -> Result<Vector3<f64>, Option<SafetyFault>> {
    let zone = TouchZone {
        at: [to.x as f32, to.y as f32],
        reach_m: ZONE_M,
        room_m: 0.0,
    };
    ctx.touch = Some(zone);
    // It may stand on something already.
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    go_above(ctx, backend, Vector3::new(hand.x, hand.y, above), rot, held).map_err(Some)?;
    let contact = [held.key];
    let mut tried: Vec<Vector3<f64>> = Vec::new();
    let mut last = None;
    for _ in 0..TOUCH_TRIES {
        let Some((room_m, shift)) = roomiest_shift(ctx, backend, to, rot, &contact, &tried) else {
            break;
        };
        tried.push(shift);
        ctx.touch = Some(TouchZone { room_m, ..zone });
        let goal = to + shift;
        go_above(ctx, backend, Vector3::new(goal.x, goal.y, above), rot, held).map_err(Some)?;
        match lower(ctx, backend, goal, rot, held, &contact) {
            Ok(()) => return Ok(shift),
            Err(f) if ran_into_something(&f) => last = Some(f),
            Err(f) => return Err(Some(f)),
        }
        let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
        go_above(ctx, backend, Vector3::new(hand.x, hand.y, above), rot, held).map_err(Some)?;
    }
    Err(last)
}

/// Move the thing through free space, at the usual speed if the usual distances can be kept.
fn go_above(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    to: Vector3<f64>,
    rot: Matrix3<f64>,
    held: &HeldVolume,
) -> Result<(), SafetyFault> {
    let zone = ctx.touch.take();
    let freely = carry_to(ctx, backend, to, rot, held);
    ctx.touch = zone;
    match freely {
        Err(f) if ran_into_something(&f) => carry_to(ctx, backend, to, rot, held),
        done => done,
    }
}

fn carry_to(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    to: Vector3<f64>,
    rot: Matrix3<f64>,
    held: &HeldVolume,
) -> Result<(), SafetyFault> {
    let contact = [held.key];
    let (path, _) = ctx.plan_verified_to_pose(backend, to, rot, held.key, &contact)?;
    let force = ctx.cfg.safety.default_force_limit_n;
    let jaw = held.grip_cmd_width_m;
    ctx.execute_verified_path(backend, &path, jaw, &contact, None, false, force)
        .map(|_| ())
}

/// The room at, and the untried shift with the most of it, near ones first among equals.
fn roomiest_shift(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    to: Vector3<f64>,
    rot: Matrix3<f64>,
    contact: &[ObjectKey],
    tried: &[Vector3<f64>],
) -> Option<(f32, Vector3<f64>)> {
    let obs = ObstacleSet::from_memory(ctx.mem, ctx.scope(contact), ctx.held);
    let mut best: Option<(f32, f32, Vector3<f64>)> = None;
    for shift in SHIFTS_M
        .iter()
        .flat_map(|x| SHIFTS_M.iter().map(move |y| Vector3::new(*x, *y, 0.0)))
    {
        if tried.iter().any(|t| (t - shift).norm() < 0.005) {
            continue;
        }
        let room = ctx.margin_among(backend, to + shift, rot, &obs);
        let score = room.min(PLENTY_M) - 0.1 * shift.norm() as f32;
        if room >= 0.0 && best.is_none_or(|b| score > b.0) {
            best = Some((score, room, shift));
        }
    }
    best.map(|(_, room, shift)| (room, shift))
}

impl SkillContext<'_> {
    /// Whether the hand can be there without breaking any distance, whatever the arm does behind it.
    pub(crate) fn has_room_at(
        &mut self,
        backend: &dyn RobotBackend,
        pos: Vector3<f64>,
        rot: Matrix3<f64>,
        contact: &[ObjectKey],
    ) -> bool {
        let obs = ObstacleSet::from_memory(self.mem, self.scope(contact), self.held);
        let query = IkQuery {
            target_pos: pos,
            target_rot: rot,
            pos_tol_m: self.cfg.spatial.safety_clearance_m as f64 * 0.5,
            rot_tol_rad: self.cfg.motion.ik_rot_tol_rad,
        };
        let found = self.planner.solve_clear_target_config(
            backend,
            self.verifier,
            &obs,
            self.held,
            &self.cfg.spatial,
            &self.cfg.motion,
            &backend.state().q,
            &query,
        );
        found.is_ok()
    }

    /// Remember that the hand ran into something here.
    pub(crate) fn note_felt(&mut self, at: Vector3<f64>, rot: &Matrix3<f64>) {
        self.felt.push(Felt {
            at,
            yaw: yaw_of(rot),
        });
    }

    /// Speed and force of the next motion, given what the caller asks for.
    pub(crate) fn gently(&self, speed: Option<f64>, force_n: f64) -> (Option<f64>, f64) {
        let Some(zone) = self.touch else {
            return (speed, force_n);
        };
        let speed = speed.unwrap_or(f64::MAX).min(speed_with(zone.room_m));
        (Some(speed), force_n.min(TOUCH_FORCE_N))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_less_room_the_slower() {
        assert_eq!(speed_with(-0.001), TIGHT_M_S);
        assert_eq!(speed_with(0.030), EASY_M_S);
        assert!(speed_with(0.002) < speed_with(0.005));
    }

    #[test]
    fn a_place_that_ran_into_something_is_not_tried_again_even_half_a_turn_on() {
        let at = Vector3::new(0.5, 0.1, 0.05);
        let felt = Felt { at, yaw: 0.4 };
        assert!(felt.covers(at + Vector3::new(0.004, 0.0, 0.0), 0.5));
        assert!(felt.covers(at, 0.4 + PI));
        assert!(!felt.covers(at, 0.4 + FRAC_PI_2));
        assert!(!felt.covers(at + Vector3::new(0.0, 0.0, 0.01), 0.4));
    }
}
