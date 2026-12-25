//! Put a held thing into an opening, by feel where the eyes are not exact enough.
//!
//! The thing is lowered until it touches. Then it glides outward in a spiral under light pressure until its tip
//! drops into the opening, and is pushed home. After letting go the camera measures how much of it still stands
//! out: a thing that merely stands on the receptacle is not in it.

use crate::backend::RobotBackend;
use crate::skills::closing::hand_yaw;
use crate::skills::feel::{Feel, spiral};
use crate::skills::free_place::{Footprint, InHand, LET_GO_M, is_over};
use crate::skills::pick::execute_pick;
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{
    DeltaEventKind, FaultKind, GraspMode, ObjectKey, ObjectSlot, SafetyFault, VisibilityState,
};
use nalgebra::{Matrix3, Vector3};
use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::time::Instant;

/// Deeper than this below the opening's edge the tip is inside and not standing on it (m).
const INSIDE_M: f64 = 0.010;
const HOVER_M: f64 = 0.030;
/// A receptacle that is this much farther along was moved. It is followed so many times.
const MOVED_M: f64 = 0.004;
const MOVED_RAD: f64 = 0.05;
const MOST_MOVES: usize = 6;
/// Dropping this far within `DROP_S` means the tip found the opening. Fingers slipping down the thing are slower.
const DROP_M: f64 = 0.0025;
const DROP_S: f64 = 1.0;
/// Light pressure for gliding, more for pushing home (N).
const GLIDE_N: f64 = 3.0;
const PUSH_N: f64 = 16.0;
/// The spiral reaches 11 mm: cameras and arm together can be that far off.
const SPIRAL_PITCH_M: f64 = 0.0012;
const SPIRAL_M_S: f64 = 0.015;
const SPIRAL_S: f64 = 21.0;
/// Time to come down softly and rest before gliding (s).
const LAND_S: f64 = 1.4;
const PUSH_S: f64 = 6.0;
/// A tip may drop in so many places before the opening is found, and the search goes on this much farther along (s).
const MOST_DROPS: usize = 4;
const SEARCH_ON_S: f64 = 0.5;
/// Home when the thing sinks less than this in `STILL_S`.
const STILL_M: f64 = 0.0003;
const STILL_S: f64 = 0.4;
/// From here on the thing is lowered by touch (m).
const NEAR_M: f64 = 0.010;
const SPEED_M_S: f64 = 0.10;
/// Difference to the expected length up to which the cameras' view of the tip is believed (m).
const TIP_TRUST_M: f64 = 0.010;
/// Share of the points that tells how far a thing reaches; the rest may be noise at its edges.
const REACH_SHARE: f64 = 0.8;
/// New pictures taken before "nothing there" is believed.
const MOST_LOOKS: usize = 4;
const FEWEST_TIP_POINTS: usize = 5;
const FEWEST_EDGE_POINTS: usize = 20;
/// Points lower than this over the edge may still be the receptacle (m).
const OUT_M: f64 = 0.005;

/// What stays the same during one insertion.
#[derive(Clone, Copy)]
struct Job {
    keys: [ObjectKey; 2],
    /// As it was seen before the thing covered it.
    receptacle: ObjectSlot,
    rot: Matrix3<f64>,
    /// Hand position (horizontal) at which the thing is over the opening.
    over: Vector3<f64>,
    edge_z: f64,
    /// The tip hangs this far below the hand.
    hang: f64,
    jaw: f64,
    /// Height of the whole thing as it stood before.
    length: f64,
    /// Seen wider than this it lies on its side.
    upright_reach: f64,
}

impl Job {
    fn at(&self, z: f64) -> Vector3<f64> {
        Vector3::new(self.over.x, self.over.y, z)
    }

    fn hover(&self) -> Vector3<f64> {
        self.at(self.edge_z + self.hang + HOVER_M)
    }

    fn touch(&self, press_n: [f64; 2], longest_s: f64) -> Feel<'_> {
        Feel {
            rot: self.rot,
            press_n,
            jaw: self.jaw,
            contact: &self.keys,
            longest_s,
        }
    }

    fn go(
        &self,
        ctx: &mut SkillContext<'_>,
        backend: &mut dyn RobotBackend,
        to: Vector3<f64>,
        contact: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        let (path, _) = ctx.plan_verified_to_pose(backend, to, self.rot, self.keys[0], contact)?;
        let limit = ctx.cfg.safety.default_force_limit_n;
        let slow = (!contact.is_empty()).then_some(SPEED_M_S);
        ctx.execute_verified_path_at_speed(
            backend, &path, self.jaw, contact, None, false, limit, slow,
        )?;
        Ok(())
    }
}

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
    let started = (Instant::now(), backend.state().timestamp_ns);
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let job = go_over(ctx, backend, source_key, receptacle_key)?;
    let job = enter(ctx, backend, job)?;
    if depth_seen(ctx, backend, &job)? >= INSIDE_M
        && let Err(f) = push_from_above(ctx, backend, &job)
        && is_stop(f.kind)
    {
        return Err(f);
    }
    // Whatever stopped the last push, what counts is how deep the thing is now.
    let depth = depth_seen(ctx, backend, &job)?;
    if depth < INSIDE_M {
        return Err(not_in(source_key, receptacle_key, depth));
    }
    ctx.trace.push_stage(
        "insert_seat",
        started.0.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(started.1) / 1_000_000,
    );
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::InsertSucceeded,
        source_key,
        receptacle_key,
        job.receptacle.pos_world,
        ctx.peak_force_n,
        FaultKind::None,
    );
    Ok(())
}

/// Hold the thing over the receptacle where that is now. Somebody may move it while the hand is on its way.
fn go_over(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    source_key: ObjectKey,
    receptacle_key: ObjectKey,
) -> Result<Job, SafetyFault> {
    let find = |ctx: &SkillContext<'_>, backend: &dyn RobotBackend| {
        let now_ns = backend.state().timestamp_ns;
        let age_ns = ctx.cfg.spatial.tracking_max_age_ns;
        let found = ctx
            .mem
            .objects
            .require_tracked(receptacle_key, now_ns, age_ns);
        found.copied()
    };
    let mut rec = find(ctx, backend)?;
    for _ in 0..MOST_MOVES {
        let mut job = prepare(ctx, backend, source_key, &rec)?;
        job.go(ctx, backend, job.hover(), &[])?;
        ctx.look(backend);
        job.edge_z = seen_edge(ctx, backend, &job);
        let now = find(ctx, backend)?;
        if !has_moved(&rec, &now) {
            return match is_seen(ctx, &job) {
                true => Ok(job),
                false => Err(SafetyFault::tracking_lost(receptacle_key, 0.0)),
            };
        }
        rec = now;
    }
    Err(SafetyFault::tracking_lost(receptacle_key, 0.0))
}

/// Whether the opening is somewhere else, so far that the hand would have to search for it.
fn has_moved(before: &ObjectSlot, now: &ObjectSlot) -> bool {
    let d = [0, 1].map(|k| f64::from(now.pos_world[k] - before.pos_world[k]));
    let turn = f64::from(Footprint::of(now).yaw - Footprint::of(before).yaw);
    let turn = (turn + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4;
    d[0].hypot(d[1]) > MOVED_M || turn.abs() > MOVED_RAD
}

/// Whether the last pictures show the receptacle's edge under the thing. A place that is only remembered may be bare
/// table by now.
fn is_seen(ctx: &SkillContext<'_>, job: &Job) -> bool {
    let area = Footprint::of(&job.receptacle);
    let cloud = &*ctx.cloud_scratch;
    let table_z = f64::from(ctx.mem.esdf.table_z().unwrap_or(0.0));
    let at_edge = |i: &usize| {
        area.contains([cloud.x[*i], cloud.y[*i]])
            && (f64::from(cloud.z[*i]) - job.edge_z).abs() < OUT_M
    };
    // Nothing can be inside of something that is lower than that.
    job.edge_z - table_z > INSIDE_M
        && (0..cloud.len()).filter(at_edge).count() >= FEWEST_EDGE_POINTS
}

/// Bring the tip into the opening (returning what was measured on the way), press the thing down as far as the fingers allow and let it go.
fn enter(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    mut job: Job,
) -> Result<Job, SafetyFault> {
    let hover = job.hover();
    job.edge_z = seen_edge(ctx, backend, &job);
    job.hang = seen_hang(ctx, backend, &job);
    let at = match press_in(ctx, backend, &job) {
        Ok(at) => at,
        Err(f) => {
            // A thing that stands on the edge falls over when it is let go: it stays in the hand for the next try.
            if !is_stop(f.kind) && ctx.held.is_some() {
                match job.go(ctx, backend, hover, &job.keys) {
                    Err(stop) if is_stop(stop.kind) => return Err(stop),
                    _ => {}
                }
            }
            return Err(f);
        }
    };
    let further = [at[0] - job.over.x, at[1] - job.over.y];
    let step = ctx
        .mem
        .eye_bias
        .felt(job.keys[0], hand_yaw(&job.rot), further);
    ctx.mem.correct_places(step);
    let_go(ctx, backend, &job, hover)?;
    Ok(job)
}

/// Find the opening and press the thing into it. Returns where the hand found it. A tip that dropped somewhere else, for
/// example beside the edge, does not sink in: the search goes on from there.
fn press_in(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
) -> Result<[f64; 2], SafetyFault> {
    let near = job.at(job.edge_z + job.hang + NEAR_M);
    let (mut searched_s, mut depth) = (0.0, 0.0);
    for _ in 0..MOST_DROPS {
        job.go(ctx, backend, near, &job.keys)?;
        let Some(found) = find_opening(ctx, backend, job, searched_s)? else {
            break;
        };
        let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
        push_home(ctx, backend, job, [hand.x, hand.y])?;
        let end = backend.forward_kinematics(&backend.state().q).ee_pos;
        depth = sunk(job, &found, end.z);
        if depth >= INSIDE_M {
            return Ok([hand.x, hand.y]);
        }
        searched_s = found.after_s + SEARCH_ON_S;
    }
    Err(not_in(job.keys[0], job.keys[1], depth))
}

fn prepare(
    ctx: &SkillContext<'_>,
    backend: &dyn RobotBackend,
    source_key: ObjectKey,
    rec: &ObjectSlot,
) -> Result<Job, SafetyFault> {
    let held = ctx
        .held
        .ok_or_else(|| SafetyFault::simple(FaultKind::GripperEmpty))?;
    let in_hand = InHand::new(ctx, &held, backend.state().jaw_width_m, LET_GO_M);
    let hand_now = backend.forward_kinematics(&backend.state().q).ee_rot;
    // Sides are set parallel; a quarter turn more or less makes no difference to a rectangle's sides. The least
    // turn from how the hand is now is best: what the cameras got wrong then stays the same at both ends.
    let now = f64::from(in_hand.thing.yaw) + hand_yaw(&hand_now);
    let turn = f64::from(Footprint::of(rec).yaw) - now;
    let turn = (turn + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4 + hand_yaw(&hand_now);
    let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), turn);
    let offset = rot * Vector3::from(held.offset_ee_local.map(f64::from));
    let half_z = ctx.mem.objects.get(source_key).map(|s| s.half_extents[2]);
    let hang = f64::from(half_z.unwrap_or(held.half_z_m)) - offset.z;
    let [x, y, z] = rec.pos_world.map(f64::from);
    let half = f64::from(rec.half_extents[2]);
    Ok(Job {
        keys: [source_key, rec.key],
        receptacle: *rec,
        rot,
        over: Vector3::new(x - offset.x, y - offset.y, 0.0),
        edge_z: z + half,
        hang,
        // Closing fully squeezes as hard as the hand can: the thing must not slide up when it is pressed down.
        jaw: ctx.cfg.robot.gripper_min_width_m,
        length: 2.0 * f64::from(held.half_z_m),
        upright_reach: upright_reach(held.half_extents_local),
    })
}

/// Height of the receptacle's edge as it is seen now. After an earlier try its remembered height may include the
/// thing that stood in it.
fn seen_edge(ctx: &SkillContext<'_>, backend: &dyn RobotBackend, job: &Job) -> f64 {
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    let below = hand.z - job.hang - 0.5 * HOVER_M;
    let area = Footprint::of(&job.receptacle);
    let cloud = &*ctx.cloud_scratch;
    let mut z: Vec<f64> = (0..cloud.len())
        .filter(|&i| area.contains([cloud.x[i], cloud.y[i]]))
        .map(|i| f64::from(cloud.z[i]))
        .filter(|z| *z < below)
        .collect();
    if z.len() < FEWEST_EDGE_POINTS {
        return job.edge_z;
    }
    z.sort_by(f64::total_cmp);
    z[z.len() * 9 / 10]
}

/// How far the tip hangs below the hand, from the points seen under it. The expected value is kept when the
/// cameras disagree too much, because the hand may hide the tip.
fn seen_hang(ctx: &SkillContext<'_>, backend: &dyn RobotBackend, job: &Job) -> f64 {
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    let reach = ctx.held.map_or(0.0, |h| f64::from(h.radius_m)) + 0.005;
    let cloud = &*ctx.cloud_scratch;
    let mut z: Vec<f64> = (0..cloud.len())
        .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]].map(f64::from))
        .filter(|p| (p[0] - hand.x).hypot(p[1] - hand.y) < reach)
        .map(|p| p[2])
        .filter(|z| *z > job.edge_z + 0.5 * HOVER_M && *z < hand.z)
        .collect();
    if z.len() < FEWEST_TIP_POINTS {
        return job.hang;
    }
    z.sort_by(f64::total_cmp);
    let seen = hand.z - z[1];
    if (seen - job.hang).abs() < TIP_TRUST_M {
        seen
    } else {
        job.hang
    }
}

/// Where the tip dropped.
#[derive(Clone, Copy, Debug)]
struct Drop {
    /// How long the spiral was then (s).
    after_s: f64,
    /// Height of the hand while the tip stood on the edge.
    on_edge_z: f64,
}

/// How deep the tip is with the hand at `hand_z`: as the cameras tell, or below the edge that the hand has felt. That
/// one counts if it is more. A plug that was 17 mm deep was once pulled out, because it had been seen too short.
fn sunk(job: &Job, found: &Drop, hand_z: f64) -> f64 {
    let as_seen = job.edge_z - (hand_z - job.hang);
    as_seen.max(found.on_edge_z - hand_z)
}

/// Glide in a spiral, of which the first `searched_s` are done, until the tip drops.
fn find_opening(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
    searched_s: f64,
) -> Result<Option<Drop>, SafetyFault> {
    let mut recent: VecDeque<(f64, f64)> = VecDeque::new();
    let how = job.touch([GLIDE_N; 2], LAND_S + (SPIRAL_S - searched_s).max(0.0));
    let along = |t: f64| searched_s + (t - LAND_S).max(0.0);
    let path = |t: f64| {
        let s = spiral(SPIRAL_PITCH_M, SPIRAL_M_S, along(t));
        [job.over.x + s[0], job.over.y + s[1]]
    };
    let mut end_s = 0.0;
    let mut on_edge_z = f64::MIN;
    let found = ctx.feel(backend, &how, path, |t, hand| {
        end_s = along(t);
        while recent.front().is_some_and(|r| r.0 < t - DROP_S) {
            recent.pop_front();
        }
        if t > LAND_S {
            recent.push_back((t, hand.z));
            on_edge_z = on_edge_z.max(hand.z);
        }
        let dropped = recent.front().is_some_and(|r| hand.z < r.1 - DROP_M);
        // Lower than the edge already: the opening is wide enough to be hit at once.
        let inside = job.edge_z - (hand.z - job.hang) >= 2.0 * INSIDE_M;
        inside || dropped
    })?;
    Ok(found.then_some(Drop {
        after_s: end_s,
        on_edge_z,
    }))
}

/// Press where the tip is now until it sinks no further.
fn push_home(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
    at: [f64; 2],
) -> Result<(), SafetyFault> {
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    let mut mark = (0.0, hand.z);
    let how = job.touch([GLIDE_N, PUSH_N], PUSH_S);
    ctx.feel(
        backend,
        &how,
        |_| at,
        |t, hand| {
            if hand.z < mark.1 - STILL_M {
                mark = (t, hand.z);
            }
            t - mark.0 > STILL_S
        },
    )
    .map(|_| ())
    // Nothing gives way at the end of the opening: that hard stop is what was looked for.
    .or_else(|f| match f.kind {
        FaultKind::ForceLimitExceeded => Ok(()),
        _ => Err(f),
    })
}

/// The fingers reach below the thing's grip and meet the receptacle first, so the rest of the way it is pushed
/// from above with the closed hand.
fn push_from_above(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
) -> Result<(), SafetyFault> {
    let slot = *ctx.mem.objects.require_tracked(
        job.keys[0],
        backend.state().timestamp_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let [x, y, z] = slot.pos_world.map(f64::from);
    let top = z + f64::from(slot.half_extents[2]);
    // The tips must be over the thing before the hand closes, or it grips what it has just let go.
    let above = top + ctx.cfg.robot.gripper_tip_overhang_m + HOVER_M;
    let above = Vector3::new(x, y, above);
    let open = Job {
        jaw: ctx.cfg.robot.gripper_max_width_m,
        ..*job
    };
    open.go(ctx, backend, above, &job.keys)?;
    ctx.settle_gripper(backend, job.jaw, 35, 400, false);
    push_home(ctx, backend, job, [x, y])?;
    job.go(ctx, backend, above, &job.keys)?;
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    Ok(())
}

/// How deep the thing is in the receptacle, from the height at which its top is seen now.
fn depth_seen(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
) -> Result<f64, SafetyFault> {
    let nowhere = not_in(job.keys[0], job.keys[1], 0.0);
    let out = standing_out(ctx, backend, job)?;
    let now = backend.state().timestamp_ns;
    let age = ctx.cfg.spatial.tracking_max_age_ns;
    let slot = ctx.mem.objects.require_observed(job.keys[0], now, age)?;
    if !is_over(slot, &job.receptacle) {
        return Err(nowhere);
    }
    let top = match out {
        Some(s) if s.reach > job.upright_reach => return Err(nowhere),
        Some(s) => s.top,
        None if must_stand_out(job.length, &job.receptacle) => return Err(nowhere),
        // Nothing stands out: it is wholly inside if its known top says so too.
        None => f64::from(slot.pos_world[2] + slot.half_extents[2]),
    };
    Ok(job.edge_z + job.length - top)
}

/// What stands out of the receptacle. Seeing nothing where something must be means at first only that the hand is in
/// the way: it leaves, and some new pictures are taken before that is believed.
fn standing_out(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
) -> Result<Option<Standing>, SafetyFault> {
    for look in 0..=MOST_LOOKS {
        let cloud = &*ctx.cloud_scratch;
        let points = (0..cloud.len()).map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]]);
        let out = Standing::over(points, &job.receptacle, job.edge_z, job.length);
        if out.is_some() || !must_stand_out(job.length, &job.receptacle) {
            return Ok(out);
        }
        if look == 0
            && let Err(f) = ctx.retreat_up(backend, &job.keys)
            && is_stop(f.kind)
        {
            return Err(f);
        }
        ctx.look(backend);
    }
    Ok(None)
}

/// Whether a thing is too long to vanish in the receptacle, which cannot be deeper than it is high. Seeing nothing
/// of such a thing means that it is gone, not that it is in.
fn must_stand_out(length: f64, receptacle: &ObjectSlot) -> bool {
    length - 2.0 * f64::from(receptacle.half_extents[2]) > 2.0 * OUT_M
}

/// What the cameras see above a receptacle's edge now. The remembered pose is not enough: it was carried along
/// with the hand, and the thing may have slid in the fingers or fallen over since.
struct Standing {
    top: f64,
    /// Horizontal distance from its middle within which most of it lies.
    reach: f64,
}

impl Standing {
    fn over(
        points: impl Iterator<Item = [f32; 3]>,
        receptacle: &ObjectSlot,
        edge_z: f64,
        length: f64,
    ) -> Option<Self> {
        let around = receptacle.pos_world.map(f64::from);
        let out: Vec<[f64; 3]> = points
            .map(|p| p.map(f64::from))
            .filter(|p| p[2] > edge_z + OUT_M && p[2] < edge_z + 1.5 * length)
            .filter(|p| (p[0] - around[0]).hypot(p[1] - around[1]) < length)
            .collect();
        if out.len() < FEWEST_TIP_POINTS {
            return None;
        }
        let at = |mut v: Vec<f64>, share: f64| {
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * share) as usize]
        };
        let axis = |k: usize| out.iter().map(|p| p[k]).collect::<Vec<_>>();
        let (x, y) = (at(axis(0), 0.5), at(axis(1), 0.5));
        let far = out.iter().map(|p| (p[0] - x).hypot(p[1] - y)).collect();
        Some(Self {
            top: at(axis(2), 0.95),
            reach: at(far, REACH_SHARE),
        })
    }
}

/// A standing thing reaches less far to the sides than a lying one; the limit lies half way between.
fn upright_reach(half: [f32; 3]) -> f64 {
    let [a, b, c] = half.map(f64::from);
    let (standing, lying) = (face_reach(a, b), face_reach(c, a.min(b)));
    if lying > standing {
        0.5 * (standing + lying)
    } else {
        standing + OUT_M
    }
}

/// Distance from the middle of a face with half sides `a` and `b` within which `REACH_SHARE` of its points lie.
fn face_reach(a: f64, b: f64) -> f64 {
    const EDGE: i32 = 10;
    let side = |i: i32| f64::from(i) / f64::from(EDGE);
    let mut far: Vec<f64> = (-EDGE..=EDGE)
        .flat_map(|i| (-EDGE..=EDGE).map(move |j| (side(i) * a).hypot(side(j) * b)))
        .collect();
    far.sort_by(f64::total_cmp);
    far[((far.len() - 1) as f64 * REACH_SHARE) as usize]
}

/// Someone wants the robot to stand still.
fn is_stop(kind: FaultKind) -> bool {
    matches!(kind, FaultKind::Cancelled | FaultKind::EmergencyStop)
}

fn not_in(source: ObjectKey, receptacle: ObjectKey, depth: f64) -> SafetyFault {
    let mut fault = SafetyFault::simple(FaultKind::MotionStalled);
    fault.subject = source;
    fault.blocker = receptacle;
    fault.metric_a = depth as f32;
    fault.metric_b = INSIDE_M as f32;
    fault
}

/// Open the hand and leave straight up.
fn let_go(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    job: &Job,
    hover: Vector3<f64>,
) -> Result<(), SafetyFault> {
    let open = ctx.cfg.robot.gripper_max_width_m;
    ctx.settle_gripper(backend, open, 35, 160, false);
    ctx.held = None;
    if let Some(s) = ctx.mem.objects.get_mut(job.keys[0]) {
        s.visibility = VisibilityState::Visible as u8;
    }
    let up = ctx.plan_verified_to_pose(backend, hover, job.rot, ObjectKey::EMPTY, &job.keys);
    if let Ok((path, _)) = up {
        let limit = ctx.cfg.safety.default_force_limit_n;
        // The thing is let go already, so a retreat that is merely blocked is no failure of this step.
        match ctx.execute_verified_path(backend, &path, open, &job.keys, None, false, limit) {
            Err(f) if is_stop(f.kind) => return Err(f),
            _ => {}
        }
    }
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLUG: [f32; 3] = [0.022, 0.014, 0.034];

    #[test]
    fn stray_points_at_the_edge_do_not_lay_a_plug_down() {
        let socket = ObjectSlot {
            pos_world: [0.5, 0.0, 0.015],
            half_extents: [0.03, 0.03, 0.015],
            ..Default::default()
        };
        let mut points = block([PLUG[0], PLUG[1]], 0.075);
        let stray = points.len() / 12;
        points.extend((0..stray).map(|i| [0.5 + 0.036, 0.0005 * i as f32, 0.05]));
        let seen = Standing::over(points.into_iter(), &socket, 0.03, 0.068).unwrap();
        assert!(seen.reach < upright_reach(PLUG), "{}", seen.reach);
    }

    #[test]
    fn a_long_thing_cannot_vanish_in_a_shallow_socket() {
        let socket = |half_z| ObjectSlot {
            half_extents: [0.03, 0.03, half_z],
            ..Default::default()
        };
        assert!(must_stand_out(0.070, &socket(0.015)));
        assert!(!must_stand_out(0.030, &socket(0.020)));
    }

    #[test]
    fn a_plug_seen_too_short_is_as_deep_as_the_hand_went() {
        let job = Job {
            keys: [ObjectKey::EMPTY; 2],
            receptacle: ObjectSlot::default(),
            rot: Matrix3::identity(),
            over: Vector3::zeros(),
            edge_z: 0.030,
            // It really hangs 14 cm below the hand.
            hang: 0.131,
            jaw: 0.0,
            length: 0.07,
            upright_reach: 0.04,
        };
        let found = Drop {
            after_s: 1.0,
            on_edge_z: 0.170,
        };
        assert!((sunk(&job, &found, 0.1524) - 0.0176).abs() < 1e-9);
        // It fell in at once and never stood on the edge.
        let at_once = Drop {
            on_edge_z: 0.150,
            ..found
        };
        assert!((sunk(&job, &at_once, 0.145) - 0.016).abs() < 1e-9);
    }

    /// Points on a box over the socket's edge.
    fn block(half: [f32; 2], top: f32) -> Vec<[f32; 3]> {
        (-10..=10)
            .flat_map(|i| (-10..=10).map(move |j| (i as f32 / 10.0, j as f32 / 10.0)))
            .map(|(i, j)| [0.5 + i * half[0], j * half[1], top])
            .collect()
    }

    fn seen(points: Vec<[f32; 3]>) -> Option<Standing> {
        let socket = ObjectSlot {
            pos_world: [0.5, 0.0, 0.015],
            half_extents: [0.024, 0.024, 0.015],
            ..Default::default()
        };
        Standing::over(points.into_iter(), &socket, 0.03, 0.068)
    }

    #[test]
    fn a_standing_plug_shows_how_deep_it_is() {
        let s = seen(block([0.022, 0.014], 0.074)).unwrap();
        assert!(s.reach < upright_reach(PLUG));
        assert!((0.03 + 0.068 - s.top - 0.024).abs() < 1e-3);
    }

    #[test]
    fn a_plug_that_fell_over_is_not_in() {
        let s = seen(block([0.034, 0.014], 0.058)).unwrap();
        assert!(s.reach > upright_reach(PLUG), "{}", s.reach);
    }

    #[test]
    fn a_swallowed_thing_leaves_nothing_to_see() {
        assert!(seen(block([0.02, 0.02], 0.03)).is_none());
    }
}
