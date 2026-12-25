//! Working where there is no room to avoid touching.
//!
//! Between things that stand close together the usual distance cannot be kept. The hand then goes to the roomiest
//! place, slowly and with little force, and fingers and payload may brush against what stands there: a loose thing
//! gives way, a fixed one is felt. What stops the hand is remembered, and another place is tried. How close each part
//! of the robot may come is decided in `swept::TouchZone`.

use crate::backend::RobotBackend;
use crate::planner::{IkQuery, rotation_error_vec};
use crate::skills::grasp_choice::{Grasp, held_part, seen_holds};
use crate::skills::pick::{GraspPose, object_grasp_yaw_rad, plan_grasp_pose, roomier_half_turn};
use crate::skills::place::lower;
use crate::skills::{SkillContext, rotate_around_axis};
use crate::swept::{HeldVolume, ObstacleSet, TouchZone};
use fulcrum_types::{FaultKind, GraspMode, MotionConfig, ObjectKey, ObjectSlot, SafetyFault};
use nalgebra::{Matrix3, Rotation3, Vector3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Speed of a motion that may touch (m/s): with no room to spare, and with `EASY_ROOM_M` of it. The arm is heavy, so
/// what it runs into feels its speed before any sensor does.
const TIGHT_M_S: f64 = 0.02;
const EASY_M_S: f64 = 0.05;
const EASY_ROOM_M: f64 = 0.007;
/// Share of the lowest speed at which a thing may move and still be reached like this.
const MOST_DRIFT: f64 = 0.4;
/// The force at which such a motion stops (N).
const TOUCH_FORCE_N: f64 = 8.0;
/// The force such a motion can use against weight and friction (N).
pub(crate) const PUSH_N: f64 = 6.0;
/// How far around the goal things may be touched: the hand's housing reaches this far (m).
const ZONE_M: f32 = 0.16;
/// The hand leaves such a place in steps of this height (m), and this many of them at most.
const RISE_M: f64 = 0.03;
const MOST_RISES: usize = 5;
/// Farthest from the straight line that a way down may go (m), and the fault code if there is no such way.
const SWING_M: f64 = 0.02;
const NO_WAY_DOWN: u32 = 41;
/// Heights tried for how far down the way is free (m).
const DOWN_M: f64 = 0.02;
/// A straight way may end this far beside its goal (m), less than the camera's error: at the edge of what is allowed
/// a hair decides.
const NUDGES_M: [[f64; 2]; 5] = [
    [0.0, 0.0],
    [0.0015, 0.0],
    [-0.0015, 0.0],
    [0.0, 0.0015],
    [0.0, -0.0015],
];
/// Points of a straight way are this close (m).
const STRAIGHT_STEP_M: f64 = 0.01;
/// Only fingers go between things, and that far up they are out. Before, the map does not count: the hand hides what
/// stands beside it.
const LEAST_RISES: usize = 2;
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
/// A thing that lands on an edge pushes the hand off it. Less than this may be anything (m); the next try goes this much
/// farther that way, up to a limit (m), if the hand had come down at all (m).
const LEAST_PUSH_M: f64 = 0.003;
const FARTHER: f64 = 1.5;
const MOST_ASIDE_M: f64 = 0.02;
const CAME_DOWN_M: f64 = 0.01;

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

/// `room_m` counts from the closest that is allowed, which is a camera error (`blur_m`) inside of what was seen. The
/// thing may also stand a camera error nearer than it was seen. Only what is left after both is certainly free.
fn speed_with(room_m: f32, blur_m: f32) -> f64 {
    let free_m = f64::from(room_m - 2.0 * blur_m);
    let ease = (free_m / EASY_ROOM_M).clamp(0.0, 1.0);
    TIGHT_M_S + (EASY_M_S - TIGHT_M_S) * ease
}

/// Slow, but not weak. A hand that is held back pulls or pushes with its damping times its speed, so the damping grows
/// as the speed shrinks. That stays below `TOUCH_FORCE_N`, at which the motion stops.
pub(crate) fn firm(motion: MotionConfig) -> MotionConfig {
    let speed = motion.fabric_max_speed_m_s.max(TIGHT_M_S);
    let more = (PUSH_N / (speed * motion.fabric_kd_pos)).max(1.0);
    MotionConfig {
        fabric_kp_pos: motion.fabric_kp_pos * more,
        fabric_kd_pos: motion.fabric_kd_pos * more,
        ..motion
    }
}

/// Whether a way from `from` down to `to` leaves the straight line by much while it is below its start.
fn swings_wide(
    from: Vector3<f64>,
    to: Vector3<f64>,
    way: impl Iterator<Item = Vector3<f64>>,
) -> bool {
    let line = to - from;
    let off = |p: Vector3<f64>| {
        let u = ((p - from).dot(&line) / line.norm_squared().max(1e-9)).clamp(0.0, 1.0);
        (p - from - line * u).norm()
    };
    way.into_iter().any(|p| p.z < from.z && off(p) > SWING_M)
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

/// Whether a thing goes away faster than a hand that feels its way could follow.
fn outruns_the_hand(slot: &ObjectSlot) -> bool {
    let [vx, vy, _] = slot.vel_world.map(f64::from);
    vx.hypot(vy) > MOST_DRIFT * TIGHT_M_S
}

/// The roomiest grasp of the thing at which the fingers do no more than brush its neighbours. None for a thing on the
/// move: while the hand creeps up to it, it is gone.
pub(crate) fn tight_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    mode: GraspMode,
    rot: Matrix3<f64>,
) -> Option<Grasp> {
    if outruns_the_hand(slot) {
        return None;
    }
    let zone = zone_of(slot);
    let before = ctx.touch.replace(zone);
    let on_surface = on_the_surface(ctx, slot, mode);
    let mut best = roomiest(ctx, backend, slot, on_surface);
    if best.is_none() {
        let on_box = on_the_box(ctx, slot, mode, rot);
        best = roomiest(ctx, backend, slot, on_box);
    }
    ctx.touch = before;
    best.map(|(room_m, g)| Grasp {
        touch: Some(TouchZone { room_m, ..zone }),
        ..g
    })
}

/// The best of these grasps that has room and has not run into something yet, and its room.
fn roomiest(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    tries: Vec<Try>,
) -> Option<(f32, Grasp)> {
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
        let half = t.grasp.half_width(slot, &turned);
        let room = ctx.grasp_room_among(backend, (p.grasp_pos, turned), (slot, half), &obs);
        // A lower grip is a firmer one: a centimetre of depth is worth two millimetres of room.
        let score = room.min(PLENTY_M) - 0.2 * t.raised_m as f32;
        if room >= 0.0 && best.as_ref().is_none_or(|b| score > b.0) {
            let pose = p.moved(turned, Vector3::zeros());
            best = Some((score, room, Grasp { pose, ..t.grasp }));
        }
    }
    best.map(|(_, room_m, g)| (room_m, g))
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
                    part_half_m: Some(0.5 * hold.width),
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
                        part_half_m: None,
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
    let mut aside = way_out(to, hand, above);
    go_above(ctx, backend, Vector3::new(hand.x, hand.y, above), rot, held).map_err(Some)?;
    let contact = [held.key];
    let mut tried: Vec<Vector3<f64>> = Vec::new();
    let mut last = None;
    for _ in 0..TOUCH_TRIES {
        let Some((room_m, shift)) =
            roomiest_shift(ctx, backend, (to, aside), rot, &contact, &tried)
        else {
            break;
        };
        tried.push(shift);
        ctx.touch = Some(TouchZone { room_m, ..zone });
        let goal = to + shift;
        go_above(ctx, backend, Vector3::new(goal.x, goal.y, above), rot, held).map_err(Some)?;
        go_near(ctx, backend, goal, above, rot, held.grip_cmd_width_m).map_err(Some)?;
        match lower(ctx, backend, goal, rot, held, &contact) {
            Ok(()) => return Ok(shift),
            Err(f) if ran_into_something(&f) => last = Some(f),
            Err(f) => return Err(Some(f)),
        }
        let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
        aside = shift + way_out(goal, hand, above);
        aside *= (MOST_ASIDE_M / aside.norm().max(MOST_ASIDE_M)).min(1.0);
        go_above(ctx, backend, Vector3::new(hand.x, hand.y, above), rot, held).map_err(Some)?;
    }
    Err(last)
}

/// What the thing ran into pushed the hand from `goal` to where it is now: there is more room on that side. How far to
/// go there the next time.
fn way_out(goal: Vector3<f64>, hand: Vector3<f64>, above: f64) -> Vector3<f64> {
    let pushed = Vector3::new(hand.x - goal.x, hand.y - goal.y, 0.0);
    let came_down = hand.z < above - CAME_DOWN_M;
    if !came_down || pushed.norm() < LEAST_PUSH_M {
        return Vector3::zeros();
    }
    pushed * (FARTHER * pushed.norm()).min(MOST_ASIDE_M) / pushed.norm()
}

/// Go down over `goal` from the height `above` as far as all the usual distances are kept on a straight way: only from
/// there on the way must be felt. `jaw_m` is what the fingers are told meanwhile. The hand hides what is below it, and
/// the way may close while it goes down: then it feels its way from where it stopped.
pub fn go_near(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    goal: Vector3<f64>,
    above: f64,
    rot: Matrix3<f64>,
    jaw_m: f64,
) -> Result<(), SafetyFault> {
    let zone = ctx.touch.take();
    let steps = ((above - goal.z) / DOWN_M) as usize;
    let way = (1..steps).find_map(|k| {
        let near = goal + Vector3::new(0.0, 0.0, DOWN_M * k as f64);
        ctx.plan_straight(backend, near, rot, &[]).ok()
    });
    let force = ctx.cfg.safety.default_force_limit_n;
    let gone = way.map_or(Ok(()), |path| {
        ctx.execute_verified_path(backend, &path, jaw_m, &[], None, false, force)
            .map(|_| ())
    });
    ctx.touch = zone;
    match gone {
        Err(f) if f.kind == FaultKind::SweptCollision => Ok(()),
        done => done,
    }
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

/// The room at, and the untried shift with the most of it, those near `aside` first among equals.
fn roomiest_shift(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    (to, aside): (Vector3<f64>, Vector3<f64>),
    rot: Matrix3<f64>,
    contact: &[ObjectKey],
    tried: &[Vector3<f64>],
) -> Option<(f32, Vector3<f64>)> {
    let obs = ObstacleSet::from_memory(ctx.mem, ctx.scope(contact), ctx.held);
    let mut best: Option<(f32, f32, Vector3<f64>)> = None;
    for step in SHIFTS_M
        .iter()
        .flat_map(|x| SHIFTS_M.iter().map(move |y| Vector3::new(*x, *y, 0.0)))
    {
        let shift = aside + step;
        if tried.iter().any(|t| (t - shift).norm() < 0.005) {
            continue;
        }
        let room = ctx.margin_among(backend, to + shift, rot, &obs);
        let score = room.min(PLENTY_M) - 0.1 * step.norm() as f32;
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

    /// Leave the place where the open hand may touch: gently until the usual distances are kept again, then as usual.
    /// The touch mode is over afterwards, whether it worked or not.
    pub fn back_out(
        &mut self,
        backend: &mut dyn RobotBackend,
        contact: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        if let Some(zone) = self.touch.take() {
            let open_m = self.cfg.robot.gripper_max_width_m;
            self.rise_out_of(backend, zone, open_m, contact)?;
        }
        self.retreat_up(backend, contact)
    }

    /// Leave `zone` gently, with the jaws `open_m` wide, until the usual distances are kept again.
    pub(crate) fn rise_out_of(
        &mut self,
        backend: &mut dyn RobotBackend,
        zone: TouchZone,
        open_m: f64,
        contact: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        for risen in 0..MOST_RISES {
            if risen >= LEAST_RISES && self.keeps_distance(backend, contact) {
                break;
            }
            let hand = backend.forward_kinematics(&backend.state().q);
            let up = hand.ee_pos + Vector3::new(0.0, 0.0, RISE_M);
            self.touch = Some(zone);
            let risen = self.rise(backend, (up, hand.ee_rot), open_m, contact);
            self.touch = None;
            risen?;
        }
        Ok(())
    }

    /// The way from where the hand is to `to`: straight in space, the turn spread over it. A straight line of joint
    /// angles bows by up to a centimetre, which is more than there is room for.
    pub fn plan_straight(
        &mut self,
        backend: &dyn RobotBackend,
        to: Vector3<f64>,
        rot: Matrix3<f64>,
        contact: &[ObjectKey],
    ) -> Result<Vec<Vec<f64>>, SafetyFault> {
        let start = backend.state().q;
        let from = backend.forward_kinematics(&start);
        let turn = rotation_error_vec(&(rot * from.ee_rot.transpose()));
        let steps = ((to - from.ee_pos).norm() / STRAIGHT_STEP_M)
            .ceil()
            .max(1.0) as usize;
        let mut path = vec![start];
        for k in 1..=steps {
            let u = k as f64 / steps as f64;
            let at = from.ee_pos + (to - from.ee_pos) * u;
            let turned = *Rotation3::new(turn * u).matrix() * from.ee_rot;
            let next =
                self.planner
                    .solve_minimal_motion_config(backend, &path[k - 1], at, turned)?;
            path.push(next);
        }
        let scope = self.scope(contact);
        self.verifier
            .verify_path(backend, self.mem, &path, scope, self.held)?;
        Ok(path)
    }

    /// The way down to a place: straight if possible. A detour may only be small: what the hand goes down to is no
    /// obstacle for it, and a wide one went right through a block on a belt with 50 N.
    pub(crate) fn plan_down(
        &mut self,
        backend: &dyn RobotBackend,
        to: Vector3<f64>,
        rot: Matrix3<f64>,
        subject: ObjectKey,
        contact: &[ObjectKey],
    ) -> Result<Vec<Vec<f64>>, SafetyFault> {
        let nudges = if self.touch.is_some() {
            NUDGES_M.len()
        } else {
            1
        };
        for [x, y] in &NUDGES_M[..nudges] {
            let near = to + Vector3::new(*x, *y, 0.0);
            if let Ok(path) = self.plan_straight(backend, near, rot, contact) {
                return Ok(path);
            }
        }
        let from = backend.forward_kinematics(&backend.state().q).ee_pos;
        let (path, _) = self.plan_verified_to_pose(backend, to, rot, subject, contact)?;
        let at = path.iter().map(|q| backend.forward_kinematics(q).ee_pos);
        if swings_wide(from, to, at) {
            return Err(SafetyFault::unreachable(
                NO_WAY_DOWN,
                to.map(|v| v as f32).into(),
            ));
        }
        Ok(path)
    }

    /// Whether the arm, as it stands now, keeps every distance.
    fn keeps_distance(&mut self, backend: &dyn RobotBackend, contact: &[ObjectKey]) -> bool {
        let obs = ObstacleSet::from_memory(self.mem, self.scope(contact), self.held);
        let q = backend.state().q;
        self.verifier
            .check_config(backend, &q, &obs, self.held, &self.cfg.spatial)
            .is_ok()
    }

    fn rise(
        &mut self,
        backend: &mut dyn RobotBackend,
        (to, rot): (Vector3<f64>, Matrix3<f64>),
        open_m: f64,
        contact: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        let (path, _) = self.plan_verified_to_pose(backend, to, rot, ObjectKey::EMPTY, contact)?;
        let force = self.cfg.safety.default_force_limit_n;
        self.execute_verified_path(backend, &path, open_m, contact, None, false, force)
            .map(|_| ())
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
        let blur_m = self.mem.esdf.quantization_error_m();
        let speed = speed
            .unwrap_or(f64::MAX)
            .min(speed_with(zone.room_m, blur_m));
        (Some(speed), force_n.min(TOUCH_FORCE_N))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A can landed on the wall of its box three times at the same place. Each time the wall had pushed the hand 9 mm
    /// towards the free side.
    #[test]
    fn what_was_felt_shows_the_way() {
        let goal = Vector3::new(0.305, 0.21, 0.17);
        let landed = Vector3::new(0.314, 0.21, 0.21);
        let next = way_out(goal, landed, 0.28);
        assert!((next - Vector3::new(0.0135, 0.0, 0.0)).norm() < 1e-9);
        let far = way_out(goal, Vector3::new(0.35, 0.21, 0.21), 0.28);
        assert!((far.norm() - MOST_ASIDE_M).abs() < 1e-9);
        let still_above = way_out(goal, Vector3::new(0.35, 0.21, 0.28), 0.28);
        assert_eq!(still_above, Vector3::zeros());
        let straight_down = way_out(goal, Vector3::new(0.306, 0.21, 0.21), 0.28);
        assert_eq!(straight_down, Vector3::zeros());
    }

    #[test]
    fn a_way_down_must_not_swing_through_the_thing() {
        let (from, to) = (Vector3::new(0.55, 0.0, 0.10), Vector3::new(0.55, 0.0, 0.04));
        let through = |x: f64, z: f64| [from, Vector3::new(x, 0.0, z), to].into_iter();
        assert!(!swings_wide(from, to, through(0.56, 0.07)));
        assert!(swings_wide(from, to, through(0.50, 0.07)));
        assert!(
            !swings_wide(from, to, through(0.50, 0.14)),
            "above it is free"
        );
    }

    #[test]
    fn the_less_room_the_slower() {
        assert_eq!(speed_with(-0.001, 0.0), TIGHT_M_S);
        assert_eq!(speed_with(0.030, 0.0035), EASY_M_S);
        assert!(speed_with(0.002, 0.0) < speed_with(0.005, 0.0));
    }

    /// The hand once felt its way for 8 s to a block that a belt carried off at 18 mm/s, while three others left too.
    #[test]
    fn nothing_on_the_move_is_reached_by_feeling_the_way() {
        let going = |v: f32| ObjectSlot {
            vel_world: [0.0, -v, 0.0],
            ..Default::default()
        };
        assert!(outruns_the_hand(&going(0.018)));
        assert!(!outruns_the_hand(&going(0.0)));
    }

    /// A finger came down on the wall of a bin with 61 N: 4.7 mm of room were counted, of which 1 mm was air.
    #[test]
    fn what_may_be_a_camera_error_is_not_room() {
        assert_eq!(speed_with(0.0047, 0.0035), TIGHT_M_S);
    }

    #[test]
    fn a_blocked_hand_never_pushes_with_the_force_at_which_it_stops() {
        for speed in [0.001, TIGHT_M_S, 0.03, EASY_M_S] {
            let usual = MotionConfig {
                fabric_kp_pos: 950.0,
                fabric_kd_pos: 125.0,
                fabric_kp_rot: 65.0,
                fabric_kd_rot: 13.0,
                fabric_nullspace_gain: 6.0,
                fabric_repulsion_gain: 18.0,
                fabric_max_speed_m_s: speed,
                rrt_max_iters: 1,
                rrt_step_rad: 0.2,
                rrt_shortcut_iters: 1,
                ik_restarts: 1,
                ik_rot_tol_rad: 0.06,
            };
            let m = firm(usual);
            let push = m.fabric_kd_pos * speed;
            assert!(push < TOUCH_FORCE_N, "{push} N at {speed} m/s");
            assert!(speed < TIGHT_M_S || push >= PUSH_N - 1e-9);
            let same = m.fabric_kp_pos / m.fabric_kd_pos - 950.0 / 125.0;
            assert!(same.abs() < 1e-9, "it slows down as before");
        }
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
