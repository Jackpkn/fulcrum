//! Contact skills as [`SkillProgram`]s: `push` (non-prehensile, with a tilt ladder so the fingertips lead
//! under overhead structures), `press`, `twist` and `pull_articulated`. Push and pull are judged by how
//! far the object's observed face moved, not by end-effector travel. Ported from the LIBERO Python
//! contact skills with identical decisions.

use crate::skills::pick_program::{GRIP_EMPTY_WIDTH_M, ObjectView, PickScene, auto_yaw};
use crate::skills::program::{
    ArmReading, MotionLimits, Outcome, Primitive, PrimitiveResult, SkillProgram, Step, WristPose,
    wrap_angle,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;

const STROKE_TOL_M: f64 = 0.01; // accept a stroke within 1 cm of the commanded travel
const STROKE_MIN_PROGRESS_M: f64 = 0.003; // a burst that moves less than this is physically blocked
const STROKE_MAX_BURSTS: usize = 5;
const FACE_MARGIN_M: f64 = 0.05; // look this far beyond the contact point for the object face
const TILT_LADDER_DEG: [f64; 6] = [0.0, 15.0, 30.0, 45.0, 55.0, 65.0];
const TRAIL_CLEARANCE_M: f64 = 0.005; // hand must trail the fingertip front by this much past an overhead structure
const OVERHEAD_MIN_POINTS: u64 = 20; // depth points needed to believe a structure is really there

/// Contact-skill input: the resolved contact point plus the same object/scene views pick uses.
#[derive(Debug, Clone, Deserialize)]
pub struct ContactInput {
    pub point: [f64; 3],
    pub object: Option<ObjectView>,
    pub scene: PickScene,
    #[serde(default)]
    pub args: Value,
}

pub(crate) type V3 = [f64; 3];

pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

pub(crate) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// Unit vector from a JSON array (first 3 finite entries), `None` if missing, non-finite or ~zero.
pub(crate) fn unit_json(v: Option<&Value>) -> Option<V3> {
    let a = v?.as_array()?;
    if a.len() < 3 {
        return None;
    }
    let x: Vec<f64> = a
        .iter()
        .take(3)
        .map(|e| e.as_f64().unwrap_or(f64::NAN))
        .collect();
    unit([x[0], x[1], x[2]])
}

pub(crate) fn unit(v: V3) -> Option<V3> {
    if !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let n = dot(v, v).sqrt();
    (n > 1e-6).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

pub(crate) fn arg_f(args: &Value, key: &str) -> Option<f64> {
    match args.get(key)? {
        Value::Null => None,
        Value::String(s) => s.trim().parse().ok(),
        v => v.as_f64(),
    }
}

/// Explicit yaw, `"auto"` (object/held major axis, else current yaw) or `None` (keep current).
pub(crate) fn resolve_yaw(args: &Value, obj: Option<&ObjectView>, s: &PickScene) -> Option<f64> {
    match args.get("yaw_rad")? {
        Value::Null => None,
        Value::String(v) if v.eq_ignore_ascii_case("auto") => Some(
            obj.or(s.held_object.as_ref())
                .map_or(s.ee_yaw, |o| auto_yaw(o, s.home_yaw)),
        ),
        _ => arg_f(args, "yaw_rad"),
    }
}

/// Optional wrist tilt `(deg, dir)`; zero tilt means "no tilt request".
pub(crate) type Tilt = Option<(f64, f64)>;

fn tilt_pose(deg: f64, dir: f64) -> Tilt {
    (deg > 0.0).then_some((deg, dir))
}

fn tilt_json(t: Tilt) -> Value {
    t.map_or_else(
        || json!({}),
        |(d, r)| json!({ "target_tilt_deg": d, "target_tilt_dir_rad": r }),
    )
}

pub(crate) fn wrist(yaw: Option<f64>, tilt: Tilt) -> WristPose {
    WristPose {
        yaw_rad: yaw,
        tilt_deg: tilt.map(|t| t.0),
        tilt_dir_rad: tilt.map_or(0.0, |t| t.1),
    }
}

pub(crate) fn limits(max_steps: Option<u32>, min_steps_before_stall: Option<u32>) -> MotionLimits {
    MotionLimits {
        max_steps,
        min_steps_before_stall,
        ..Default::default()
    }
}

pub(crate) fn mv(
    xyz: V3,
    yaw: Option<f64>,
    tilt: Tilt,
    stall: bool,
    lim: MotionLimits,
) -> Primitive {
    Primitive::MoveTo {
        xyz,
        wrist: wrist(yaw, tilt),
        allow_contact_stall: stall,
        limits: lim,
    }
}

/// Retreat to the home pose after a contact skill.
pub(crate) fn home(s: &PickScene, flat: bool) -> Primitive {
    Primitive::MoveTo {
        xyz: s.home_ee,
        wrist: WristPose {
            yaw_rad: Some(s.home_yaw),
            tilt_deg: flat.then_some(0.0),
            tilt_dir_rad: 0.0,
        },
        allow_contact_stall: true,
        limits: limits(Some(95), Some(35)),
    }
}

pub(crate) fn grip(closed: bool, settle_steps: u32) -> Primitive {
    Primitive::Grip {
        closed,
        settle_steps,
    }
}

pub(crate) fn phase(name: &str) -> Primitive {
    Primitive::Phase { name: name.into() }
}

pub(crate) fn motion_fault(stalled: bool) -> Step {
    Step::fail(
        if stalled {
            "SweptCollision"
        } else {
            "UnreachablePose"
        },
        json!({}),
    )
}

/// FK self-model at the stroke end: (fingertip lead, body lead) along `u`, finger reach height below the
/// body, and the hand's half-width across the push.
fn link_leads(caps: &[[f64; 7]], names: &[String], end: V3, u: V3) -> (f64, f64, f64, f64) {
    let perp = [-u[1], u[0], 0.0];
    let (mut finger_lead, mut body_lead) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut body_low, mut hand_half_w) = (f64::INFINITY, 0.0f64);
    for (c, name) in caps.iter().zip(names) {
        let (r, lname) = (c[6], name.to_lowercase());
        for pt in [[c[0], c[1], c[2]], [c[3], c[4], c[5]]] {
            let lead = dot(sub(pt, end), u) + r;
            if lname.contains("finger") {
                finger_lead = finger_lead.max(lead);
            } else {
                body_lead = body_lead.max(lead);
                body_low = body_low.min((pt[2] - end[2]) - r);
                if lname.contains("hand") {
                    hand_half_w = hand_half_w.max(dot(sub(pt, end), perp).abs() + r);
                }
            }
        }
    }
    (finger_lead, body_lead, body_low, hand_half_w)
}

/// Drive toward `end` in bursts until reached or physically blocked, escalating the wrist pose ladder
/// whenever a burst stalls; contact itself is the feedback signal.
struct Stroke {
    end: V3,
    axis: V3,
    yaw: Option<f64>,
    ladder: Vec<Tilt>,
    level: usize,
    moves: usize,
    start: V3,
    before: V3,
}

impl Stroke {
    fn new(end: V3, axis: V3, yaw: Option<f64>, ladder: Vec<Tilt>, ee: V3) -> Self {
        let ladder = if ladder.is_empty() {
            vec![None]
        } else {
            ladder
        };
        Self {
            end,
            axis,
            yaw,
            ladder,
            level: 0,
            moves: 1,
            start: ee,
            before: ee,
        }
    }

    fn burst(&self) -> Primitive {
        mv(
            self.end,
            self.yaw,
            self.ladder[self.level],
            true,
            limits(Some(95), None),
        )
    }

    /// After a burst: the next burst, or `None` when the stroke is over.
    fn advance(&mut self, ee: V3, reached: bool) -> Option<Primitive> {
        if reached {
            return None;
        }
        if dot(sub(ee, self.before), self.axis) < STROKE_MIN_PROGRESS_M {
            if self.level + 1 >= self.ladder.len() {
                return None;
            }
            self.level += 1;
        }
        if self.moves >= STROKE_MAX_BURSTS + self.ladder.len() {
            return None;
        }
        self.moves += 1;
        self.before = ee;
        Some(self.burst())
    }

    fn report(&self, ee: V3) -> Value {
        let requested = dot(sub(self.end, self.start), self.axis);
        let achieved = dot(sub(ee, self.start), self.axis);
        json!({
            "requested_m": round4(requested),
            "achieved_m": round4(achieved),
            "remaining_m": round4(requested - achieved),
            "complete": requested - achieved <= STROKE_TOL_M,
            "final_pose": tilt_json(self.ladder[self.level]),
        })
    }
}

/// Judge a contact skill by how far the object's observed face moved.
fn object_verdict(stroke: Value, requested_m: f64, moved_m: Option<f64>) -> Value {
    let mut res = json!({ "stroke": stroke, "object_requested_m": round4(requested_m) });
    match moved_m {
        None => {
            res["ok"] = json!(false);
            res["fault"] = json!({ "kind": "ObjectNotObserved" });
        }
        Some(m) => {
            res["object_moved_m"] = json!(round4(m));
            let ok = m >= requested_m - STROKE_TOL_M;
            res["ok"] = json!(ok);
            if !ok {
                res["fault"] = json!({ "kind": "ObjectShortOfTarget", "remaining_m": round4(requested_m - m) });
            }
        }
    }
    res
}

pub(crate) fn measured(o: Option<&Outcome>) -> Option<f64> {
    match o.map(|o| &o.result) {
        Some(PrimitiveResult::Measured { value }) => *value,
        _ => None,
    }
}

pub(crate) fn motion(o: Option<&Outcome>) -> Option<(bool, bool)> {
    match o.map(|o| &o.result) {
        Some(PrimitiveResult::Motion { reached, stalled }) => Some((*reached, *stalled)),
        _ => None,
    }
}

pub(crate) fn arm(o: Option<&Outcome>) -> ArmReading {
    o.map(|o| o.arm).unwrap_or_default()
}

/// Shared primitive queue: a program emits a batch and is only consulted again once it drains.
#[derive(Default)]
pub(crate) struct Queue(pub(crate) VecDeque<Primitive>);

impl Queue {
    pub(crate) fn act(&mut self, prims: impl IntoIterator<Item = Primitive>) -> Step {
        self.0.extend(prims);
        Step::act(
            self.0
                .pop_front()
                .expect("act requires at least one primitive"),
        )
    }
}

pub(crate) fn done(report: Value) -> Step {
    Step::Done { report }
}

pub(crate) fn protocol_error(stage: &str) -> Step {
    Step::fail("ProtocolError", json!({ "stage": stage }))
}

// ---------------------------------------------------------------------------------------------
// push
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum PushStage {
    Start,
    FaceBefore,
    LadderReach,
    LadderOverhead,
    LadderTilt(usize),
    InvalidApproach,
    ApproachHigh,
    StrokeStart,
    Stroke,
    FaceAfter,
    Verdict,
    Finished,
}

pub struct Push {
    inp: ContactInput,
    stage: PushStage,
    q: Queue,
    u: V3,
    behind: V3,
    end: V3,
    yaw: Option<f64>,
    tilt_dir: f64,
    requested: f64,
    face_before: Option<f64>,
    face_after: Option<f64>,
    need_trail: f64,
    ladder: Vec<Tilt>,
    pre: Option<(V3, V3)>,
    stroke: Option<Stroke>,
    stroke_report: Value,
}

impl Push {
    pub fn new(inp: ContactInput) -> Self {
        Self {
            inp,
            stage: PushStage::Start,
            q: Queue::default(),
            u: [0.0; 3],
            behind: [0.0; 3],
            end: [0.0; 3],
            yaw: None,
            tilt_dir: 0.0,
            requested: 0.0,
            face_before: None,
            face_after: None,
            need_trail: 0.0,
            ladder: Vec::new(),
            pre: None,
            stroke: None,
            stroke_report: Value::Null,
        }
    }

    fn face(&self) -> Primitive {
        Primitive::FaceOffset {
            anchor: self.inp.point,
            dir: self.u,
            lead_in_m: FACE_MARGIN_M,
            reach_m: self.requested + FACE_MARGIN_M,
        }
    }

    fn caps_at(&self, tilt_deg: f64) -> Primitive {
        Primitive::CapsulesAtPose {
            xyz: self.end,
            wrist: WristPose {
                yaw_rad: Some(self.yaw.unwrap_or(self.inp.scene.ee_yaw)),
                tilt_deg: Some(tilt_deg),
                tilt_dir_rad: self.tilt_dir,
            },
        }
    }

    fn start(&mut self) -> Step {
        let (p, a, s) = (self.inp.point, &self.inp.args, &self.inp.scene);
        let Some(t) = a.get("target_xyz").and_then(Value::as_array).and_then(|v| {
            let x: Vec<f64> = v.iter().filter_map(Value::as_f64).collect();
            (x.len() >= 3).then(|| [x[0], x[1], x[2]])
        }) else {
            return Step::fail("InvalidTarget", json!({}));
        };
        let Some(u) = unit(sub(t, p)) else {
            return Step::fail("InvalidTarget", json!({}));
        };
        let behind_m = arg_f(a, "behind_m").unwrap_or(if self.inp.object.is_some() {
            0.06
        } else {
            0.04
        });
        let mut behind = sub(p, scale(u, behind_m));
        behind[2] = (s.table_z + 0.015).max(behind[2]);
        let mut end = t;
        end[2] = (s.table_z + 0.015).max(end[2]);
        self.yaw = resolve_yaw(a, self.inp.object.as_ref(), s);
        (self.u, self.behind, self.end) = (u, behind, end);
        self.requested = dot(sub(t, p), u);
        self.tilt_dir = u[1].atan2(u[0]);
        self.stage = PushStage::FaceBefore;
        let face = self.face();
        self.q.act([face])
    }

    /// Ladder known: grip, then the high approach (or the invalid-approach fault after gripping).
    fn approach(&mut self) -> Step {
        let s = self.inp.scene.clone();
        let a = &self.inp.args;
        let closed = a
            .get("gripper_closed")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let prims = [phase("approach"), grip(closed, 8)];
        let horiz = match a.get("approach_dir").filter(|v| !v.is_null()) {
            Some(v) => match unit_json(Some(v)) {
                Some(d) => Some(d),
                None => {
                    self.stage = PushStage::InvalidApproach;
                    return self.q.act(prims);
                }
            },
            None if self.u[2].abs() < 0.45 => {
                let b = self.behind;
                let overhang = s.clusters.iter().any(|cl| {
                    (cl.centroid[0] - b[0]).hypot(cl.centroid[1] - b[1])
                        < 0.12f64.max(cl.half_extents[0].max(cl.half_extents[1]) + 0.03)
                        && (cl.centroid[2] + cl.half_extents[2]) > b[2] + 0.05
                });
                if overhang {
                    unit([self.u[0], self.u[1], 0.0])
                } else {
                    None
                }
            }
            None => None,
        };
        let z_lift = arg_f(a, "approach_lift_m").unwrap_or(0.14);
        let high = match horiz {
            Some(h) => {
                let mut pre = sub(self.behind, scale(h, 0.12));
                pre[2] = (s.table_z + 0.015).max(pre[2]);
                let high = [pre[0], pre[1], (pre[2] + z_lift).max(s.table_z + 0.24)];
                self.pre = Some((pre, high));
                high
            }
            None => [self.behind[0], self.behind[1], self.behind[2] + z_lift],
        };
        self.stage = PushStage::ApproachHigh;
        let yaw = self.yaw;
        self.q.act(
            prims
                .into_iter()
                .chain([mv(high, yaw, None, false, MotionLimits::default())]),
        )
    }

    fn finish_ladder(&mut self, ladder: Vec<Tilt>) -> Step {
        self.ladder = ladder;
        self.approach()
    }
}

impl SkillProgram for Push {
    fn next(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(p) = self.q.0.pop_front() {
            return Step::act(p);
        }
        let stage = self.stage;
        self.stage = PushStage::Finished;
        match stage {
            PushStage::Start => self.start(),
            PushStage::FaceBefore => {
                self.face_before = measured(o);
                if let Some(deg) = arg_f(&self.inp.args, "tilt_deg") {
                    let dir = arg_f(&self.inp.args, "tilt_dir_rad").unwrap_or(self.tilt_dir);
                    return self.finish_ladder(vec![tilt_pose(deg, dir)]);
                }
                if self.u[2].abs() > 0.45 {
                    return self.finish_ladder(vec![None]);
                }
                self.stage = PushStage::LadderReach;
                let caps = self.caps_at(0.0);
                self.q.act([caps])
            }
            PushStage::LadderReach => {
                let Some(PrimitiveResult::Capsules { caps, names }) = o.map(|o| &o.result) else {
                    return protocol_error("ladder_reach");
                };
                let (_, _, reach_h, half_w) = link_leads(caps, names, self.end, self.u);
                self.stage = PushStage::LadderOverhead;
                self.q.act([Primitive::OverheadPoints {
                    origin: self.inp.point,
                    dir: self.u,
                    max_t_m: self.requested + FACE_MARGIN_M,
                    half_width_m: half_w,
                    min_dz_m: reach_h,
                }])
            }
            PushStage::LadderOverhead => {
                let Some(PrimitiveResult::Overhead { count, t_p2 }) = o.map(|o| &o.result) else {
                    return protocol_error("ladder_overhead");
                };
                let (Some(t_obs), true) = (*t_p2, *count >= OVERHEAD_MIN_POINTS) else {
                    return self.finish_ladder(vec![None]);
                };
                // Hand front at the end = face travel - trail; it must stay behind the overhead structure.
                self.need_trail = (self.requested - t_obs).min(0.0) + TRAIL_CLEARANCE_M;
                self.stage = PushStage::LadderTilt(0);
                let caps = self.caps_at(TILT_LADDER_DEG[0]);
                self.q.act([caps])
            }
            PushStage::LadderTilt(i) => {
                let Some(PrimitiveResult::Capsules { caps, names }) = o.map(|o| &o.result) else {
                    return protocol_error("ladder_tilt");
                };
                let (finger_lead, body_lead, _, _) = link_leads(caps, names, self.end, self.u);
                if !self.ladder.is_empty() || finger_lead - body_lead >= self.need_trail {
                    self.ladder
                        .push(tilt_pose(TILT_LADDER_DEG[i], self.tilt_dir));
                }
                if i + 1 < TILT_LADDER_DEG.len() {
                    self.stage = PushStage::LadderTilt(i + 1);
                    let caps = self.caps_at(TILT_LADDER_DEG[i + 1]);
                    return self.q.act([caps]);
                }
                let ladder = std::mem::take(&mut self.ladder);
                let ladder = if ladder.is_empty() {
                    vec![tilt_pose(
                        TILT_LADDER_DEG[TILT_LADDER_DEG.len() - 1],
                        self.tilt_dir,
                    )]
                } else {
                    ladder
                };
                self.finish_ladder(ladder)
            }
            PushStage::InvalidApproach => Step::fail("InvalidTarget", json!({})),
            PushStage::ApproachHigh => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("approach_high");
                };
                if !reached {
                    return motion_fault(stalled);
                }
                let (yaw, tilt) = (self.yaw, self.ladder[0]);
                let mut prims = vec![phase("scoop_slide")];
                if let Some((pre, _)) = self.pre {
                    prims.push(mv(pre, yaw, tilt, true, MotionLimits::default()));
                }
                prims.push(mv(self.behind, yaw, tilt, true, MotionLimits::default()));
                self.stage = PushStage::StrokeStart;
                self.q.act(prims)
            }
            PushStage::StrokeStart => {
                let st = Stroke::new(
                    self.end,
                    self.u,
                    self.yaw,
                    self.ladder.clone(),
                    arm(o).ee_pos,
                );
                let burst = st.burst();
                self.stroke = Some(st);
                self.stage = PushStage::Stroke;
                self.q.act([burst])
            }
            PushStage::Stroke => {
                let (Some((reached, _)), Some(st)) = (motion(o), self.stroke.as_mut()) else {
                    return protocol_error("stroke");
                };
                let ee = arm(o).ee_pos;
                if let Some(burst) = st.advance(ee, reached) {
                    self.stage = PushStage::Stroke;
                    return self.q.act([burst]);
                }
                self.stroke_report = st.report(ee);
                let z_lift = arg_f(&self.inp.args, "approach_lift_m").unwrap_or(0.14);
                let mut prims = match self.pre {
                    Some((pre, high)) => vec![
                        mv(pre, None, None, true, limits(Some(65), Some(35))),
                        mv(high, None, None, true, limits(None, Some(35))),
                    ],
                    None => {
                        let up = [self.end[0], self.end[1], self.end[2] + z_lift];
                        vec![mv(up, None, None, true, limits(None, Some(35)))]
                    }
                };
                prims.extend([Primitive::Idle, home(&self.inp.scene, true), self.face()]);
                self.stage = PushStage::FaceAfter;
                self.q.act(prims)
            }
            PushStage::FaceAfter => {
                self.face_after = measured(o);
                let mut prims = Vec::new();
                if self.inp.object.is_some() {
                    prims.push(Primitive::ObserveWorld);
                }
                prims.push(Primitive::RecordFrame);
                self.stage = PushStage::Verdict;
                self.q.act(prims)
            }
            PushStage::Verdict => {
                let moved = self.face_before.zip(self.face_after).map(|(b, a)| a - b);
                done(object_verdict(
                    self.stroke_report.clone(),
                    self.requested,
                    moved,
                ))
            }
            PushStage::Finished => protocol_error("finished"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// pull_articulated
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum PullStage {
    Start,
    FaceBefore,
    ApproachHigh,
    Aperture,
    RetryFront,
    AtFront,
    AtBar,
    Grasped,
    Stroke,
    Released,
    BackedOut,
    Recorded,
    FaceAfter,
    Finished,
}

/// Standoff in front of the handle along the pull direction, and the lift above it, for the horizontal
/// approach (m). The hand comes in at bar height, never down from above the drawer.
mod recovery;
const PULL_STANDOFF_M: f64 = 0.10;
const PULL_LIFT_M: f64 = 0.12;
/// Stroke segment length (m). The drawer's joint damping force is damping * speed; short segments keep
/// that below the pinch friction so the grip is not dragged off the bar.
const PULL_SEGMENT_M: f64 = 0.02;

/// Horizontal wrist for pulling along `ax`. The fingers point against the pull (into the drawer front),
/// so the tilt direction is the direction of `-ax`. Yaw is the representative of that direction mod pi
/// in [0, pi): the jaws then close vertically, pinching the bar across its height while the hand slides
/// along the pull. The branch matters for reachability: the other branch stalls on the approach.
fn pull_wrist(ax: V3) -> (f64, Tilt) {
    let dir = (-ax[1]).atan2(-ax[0]);
    (dir.rem_euclid(std::f64::consts::PI), tilt_pose(90.0, dir))
}

pub struct Pull {
    inp: ContactInput,
    stage: PullStage,
    q: Queue,
    ax: V3,
    dist: f64,
    yaw: Option<f64>,
    tilt: Tilt,
    face_before: Option<f64>,
    retried: bool,
    jaw_closed: f64,
    grip_held: bool,
    slipped: bool,
    hand_start: V3,
    last_travel: f64,
    stroke: Option<Stroke>,
    stroke_report: Value,
}

/// Stroke report in the same shape as `Stroke::report`, measured from the grasp position.
fn pull_stroke_report(requested: f64, achieved: f64, tilt: Tilt) -> Value {
    json!({
        "requested_m": round4(requested),
        "achieved_m": round4(achieved),
        "remaining_m": round4(requested - achieved),
        "complete": requested - achieved <= STROKE_TOL_M,
        "final_pose": tilt_json(tilt),
    })
}

impl Pull {
    pub fn new(inp: ContactInput) -> Self {
        Self {
            inp,
            stage: PullStage::Start,
            q: Queue::default(),
            ax: [0.0; 3],
            dist: 0.0,
            yaw: None,
            tilt: None,
            face_before: None,
            retried: false,
            jaw_closed: 0.0,
            grip_held: false,
            slipped: false,
            hand_start: [0.0; 3],
            last_travel: 0.0,
            stroke: None,
            stroke_report: Value::Null,
        }
    }

    fn face(&self) -> Primitive {
        Primitive::FaceOffset {
            anchor: self.inp.point,
            dir: scale(self.ax, -1.0),
            lead_in_m: self.dist + FACE_MARGIN_M,
            reach_m: FACE_MARGIN_M,
        }
    }

    /// Next stroke segment from `ee`, at most `PULL_SEGMENT_M` further along the pull.
    fn segment(&mut self, ee: V3) -> Primitive {
        let travelled = dot(sub(ee, self.hand_start), self.ax);
        let step = PULL_SEGMENT_M.min(self.dist - travelled);
        let st = Stroke::new(
            add(ee, scale(self.ax, step)),
            self.ax,
            self.yaw,
            vec![self.tilt],
            ee,
        );
        let mut burst = st.burst();
        // Default arm tolerance (12 mm) exceeds the object travel
        // tolerance. Finish the last segment with a tighter servo bound.
        if self.dist - travelled <= PULL_SEGMENT_M {
            if let Primitive::MoveTo { limits, .. } = &mut burst {
                limits.tol_m = Some(STROKE_TOL_M * 0.4);
            }
        }
        self.stroke = Some(st);
        burst
    }
}

impl Pull {
    /// End the stroke at `ee`: record the report, decide whether the grip held, then release.
    fn finish_stroke(&mut self, ee: V3, jaw_now: f64) -> Step {
        let achieved = dot(sub(ee, self.hand_start), self.ax);
        self.stroke_report = pull_stroke_report(self.dist, achieved, self.tilt);
        // Fingers closing fully means the handle was never between them (or slipped out).
        self.grip_held = self.jaw_closed > GRIP_EMPTY_WIDTH_M && jaw_now > GRIP_EMPTY_WIDTH_M;
        self.stage = PullStage::Released;
        self.q.act([grip(false, 12)])
    }
}

impl SkillProgram for Pull {
    fn next(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(p) = self.q.0.pop_front() {
            return Step::act(p);
        }
        let stage = self.stage;
        self.stage = PullStage::Finished;
        let p = self.inp.point;
        let s = self.inp.scene.clone();
        match stage {
            PullStage::Start => {
                let Some(ax) = unit_json(self.inp.args.get("pull_axis_hint")) else {
                    return Step::fail("InvalidTarget", json!({}));
                };
                self.ax = ax;
                self.dist = arg_f(&self.inp.args, "distance_m").unwrap_or(0.14);
                self.stage = PullStage::FaceBefore;
                let face = self.face();
                self.q.act([face])
            }
            PullStage::FaceBefore => {
                self.face_before = measured(o);
                let (yaw, tilt) = pull_wrist(self.ax);
                let low = p[2] - s.table_z < s.gripper_max_width_m && self.ax[2].abs() < 0.1;
                // A vertical jaw plane puts the long side of the palm on the table.
                // Roll the jaws diagonally and lift the rear of the wrist.
                if low {
                    let width = s.gripper_max_width_m;
                    for c in &s.clusters {
                        let v = sub(c.centroid, p);
                        let along = dot(v, self.ax);
                        let side = (v[0] * self.ax[1] - v[1] * self.ax[0]).abs();
                        let radius = c.half_extents[0].max(c.half_extents[1]);
                        if along > radius
                            && along - radius < self.dist + 1.5 * width
                            && side < radius + width
                            && c.centroid[2] + c.half_extents[2] > p[2] - width * 0.5
                        {
                            return Step::fail(
                                "PullCorridorBlocked",
                                json!({"obstacle":c.centroid,"radius_m":radius}),
                            );
                        }
                    }
                    self.yaw = Some(yaw + 1.);
                    self.tilt = tilt_pose(62., (-self.ax[1]).atan2(-self.ax[0]));
                    self.stage = PullStage::Aperture;
                    return self.q.act([
                        grip(false, 8),
                        Primitive::SetAperture {
                            width_m: 0.75 * width,
                        },
                    ]);
                }
                self.yaw = Some(yaw);
                self.tilt = tilt;
                let front = add(p, scale(self.ax, PULL_STANDOFF_M));
                let high = [front[0], front[1], front[2] + PULL_LIFT_M];
                self.stage = PullStage::ApproachHigh;
                self.q.act([
                    grip(false, 8),
                    mv(high, self.yaw, self.tilt, false, MotionLimits::default()),
                ])
            }
            PullStage::Aperture => {
                let width = arm(o).jaw_width_m;
                if !(0.65..=0.85).contains(&(width / s.gripper_max_width_m)) {
                    return Step::fail("ApertureUnverified", json!({"jaw_width_m":width}));
                }
                let mut high = add(p, scale(self.ax, PULL_STANDOFF_M));
                high[2] += PULL_LIFT_M;
                self.stage = PullStage::ApproachHigh;
                self.q.act([mv(
                    high,
                    self.yaw,
                    self.tilt,
                    false,
                    MotionLimits::default(),
                )])
            }
            PullStage::ApproachHigh => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("approach_high");
                };
                if !reached {
                    return motion_fault(stalled);
                }
                let front = add(p, scale(self.ax, PULL_STANDOFF_M));
                self.stage = PullStage::AtFront;
                self.q.act([mv(
                    front,
                    self.yaw,
                    self.tilt,
                    true,
                    MotionLimits {
                        tol_m: Some(0.005),
                        ..Default::default()
                    },
                )])
            }
            PullStage::RetryFront => {
                if !matches!(motion(o), Some((true, _))) {
                    return Step::fail("RetreatBlocked", json!({}));
                }
                self.yaw = self.yaw.map(|yaw| yaw - 0.05);
                self.tilt = tilt_pose(65., (-self.ax[1]).atan2(-self.ax[0]));
                self.stage = PullStage::AtFront;
                self.q.act([mv(
                    add(p, scale(self.ax, PULL_STANDOFF_M)),
                    self.yaw,
                    self.tilt,
                    true,
                    MotionLimits {
                        tol_m: Some(0.005),
                        ..Default::default()
                    },
                )])
            }
            PullStage::AtFront | PullStage::AtBar => {
                let at_bar = matches!(stage, PullStage::AtBar);
                let goal = if at_bar {
                    p
                } else {
                    add(p, scale(self.ax, PULL_STANDOFF_M))
                };
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("handle_approach");
                };
                let actual = arm(o).ee_pos;
                let diff = sub(actual, goal);
                let error = dot(diff, diff).sqrt();
                let tolerance = if at_bar { 0.006 } else { 0.014 };
                if at_bar
                    && stalled
                    && !self.retried
                    && recovery::axial_stall(diff, self.ax, s.gripper_max_width_m)
                    && self.tilt.is_some_and(|t| t.0 == 62.)
                {
                    // Back out with jaws open before a single different approach.
                    self.retried = true;
                    self.stage = PullStage::RetryFront;
                    return self.q.act([mv(
                        add(p, scale(self.ax, PULL_STANDOFF_M)),
                        self.yaw,
                        self.tilt,
                        true,
                        MotionLimits::default(),
                    )]);
                }
                if !reached || !error.is_finite() || error > tolerance {
                    return Step::fail(
                        "HandleNotReached",
                        json!({"at_bar":at_bar,"goal":goal,"actual":actual,"error_m":error,"stalled":stalled}),
                    );
                }
                if at_bar {
                    self.stage = PullStage::Grasped;
                    self.q.act([grip(true, 22)])
                } else {
                    self.stage = PullStage::AtBar;
                    self.q.act([mv(
                        p,
                        self.yaw,
                        self.tilt,
                        true,
                        MotionLimits {
                            tol_m: Some(0.005),
                            ..Default::default()
                        },
                    )])
                }
            }
            PullStage::Grasped => {
                let a = arm(o);
                self.jaw_closed = a.jaw_width_m;
                self.hand_start = a.ee_pos;
                self.last_travel = 0.0;
                if !a.jaw_width_m.is_finite() || a.jaw_width_m <= GRIP_EMPTY_WIDTH_M * 2. {
                    self.slipped = true;
                    return self.finish_stroke(a.ee_pos, a.jaw_width_m);
                }
                let burst = self.segment(a.ee_pos);
                self.stage = PullStage::Stroke;
                self.q.act([burst])
            }
            PullStage::Stroke => {
                let (Some((reached, _)), true) = (motion(o), self.stroke.is_some()) else {
                    return protocol_error("stroke");
                };
                let a = arm(o);
                // Open-loop slip check: a jaw that closed onto nothing means the bar is no longer held.
                if a.jaw_width_m <= GRIP_EMPTY_WIDTH_M {
                    self.slipped = true;
                    return self.finish_stroke(a.ee_pos, a.jaw_width_m);
                }
                let next = match self.stroke.as_mut() {
                    Some(st) => st.advance(a.ee_pos, reached),
                    None => None,
                };
                if let Some(burst) = next {
                    self.stage = PullStage::Stroke;
                    return self.q.act([burst]);
                }
                let travelled = dot(sub(a.ee_pos, self.hand_start), self.ax);
                // A segment the hand could not advance (end of travel or blocked) ends the stroke.
                let progressed = travelled - self.last_travel > STROKE_MIN_PROGRESS_M;
                self.last_travel = travelled;
                if reached && progressed && self.dist - travelled > STROKE_TOL_M {
                    let burst = self.segment(a.ee_pos);
                    self.stage = PullStage::Stroke;
                    return self.q.act([burst]);
                }
                self.finish_stroke(a.ee_pos, a.jaw_width_m)
            }
            // Even a high drawer has a protruding bar. Back out along the
            // measured pull axis before rotating the wrist or lifting.
            PullStage::Released => {
                self.stage = PullStage::BackedOut;
                let away = add(arm(o).ee_pos, scale(self.ax, 0.06));
                self.q
                    .act([mv(away, self.yaw, self.tilt, true, MotionLimits::default())])
            }
            PullStage::BackedOut => {
                if !matches!(motion(o), Some((true, _))) {
                    return Step::fail("RetreatBlocked", json!({}));
                }
                let up = add(arm(o).ee_pos, [0.0, 0.0, 0.14]);
                self.stage = PullStage::Recorded;
                self.q.act([
                    mv(up, None, None, true, limits(None, Some(35))),
                    home(&s, false),
                    Primitive::RecordFrame,
                ])
            }
            PullStage::Recorded => {
                if !self.grip_held {
                    let kind = if self.slipped {
                        "GripperSlipped"
                    } else {
                        "GripperEmpty"
                    };
                    return done(json!({
                        "ok": false,
                        "fault": { "kind": kind, "jaw_width_m": round4(self.jaw_closed) },
                        "stroke": self.stroke_report,
                    }));
                }
                self.stage = PullStage::FaceAfter;
                let face = self.face();
                self.q.act([face])
            }
            PullStage::FaceAfter => {
                let moved = self.face_before.zip(measured(o)).map(|(b, a)| b - a);
                done(object_verdict(self.stroke_report.clone(), self.dist, moved))
            }
            PullStage::Finished => protocol_error("finished"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// press / twist: approach, act, retreat
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum SimpleStage {
    Start,
    ApproachHigh,
    Act,
    Finished,
}

/// `press` (push along `axis` by `depth_m`) and `twist` (grasp and rotate the wrist by `angle_rad`).
pub struct PressOrTwist {
    inp: ContactInput,
    twist: bool,
    stage: SimpleStage,
    q: Queue,
    yaw: Option<f64>,
    ax: V3,
}

impl PressOrTwist {
    pub fn press(inp: ContactInput) -> Self {
        Self {
            inp,
            twist: false,
            stage: SimpleStage::Start,
            q: Queue::default(),
            yaw: None,
            ax: [0.0; 3],
        }
    }

    pub fn twist(inp: ContactInput) -> Self {
        Self {
            twist: true,
            ..Self::press(inp)
        }
    }

    fn act_moves(&self) -> Vec<Primitive> {
        let (p, s, a) = (self.inp.point, &self.inp.scene, &self.inp.args);
        if !self.twist {
            let depth = arg_f(a, "depth_m").unwrap_or(0.02);
            return vec![
                mv(
                    add(p, scale(self.ax, depth)),
                    None,
                    None,
                    true,
                    MotionLimits::default(),
                ),
                mv(
                    sub(p, scale(self.ax, 0.14)),
                    None,
                    None,
                    true,
                    limits(None, Some(35)),
                ),
                home(s, false),
                Primitive::RecordFrame,
            ];
        }
        let angle = arg_f(a, "angle_rad").unwrap_or(1.57);
        let start_yaw = self.yaw.unwrap_or(s.ee_yaw);
        let n_seg = 2usize.max((angle.abs() / 0.6).ceil() as usize);
        let mut prims = vec![
            mv(p, Some(start_yaw), None, true, MotionLimits::default()),
            grip(true, 16),
        ];
        for k in 1..=n_seg {
            let seg_yaw = wrap_angle(start_yaw + angle * (k as f64 / n_seg as f64));
            prims.push(mv(p, Some(seg_yaw), None, true, limits(Some(35), None)));
        }
        prims.extend([
            grip(false, 10),
            mv(
                [p[0], p[1], p[2] + 0.16],
                None,
                None,
                true,
                limits(None, Some(35)),
            ),
            home(s, false),
            Primitive::RecordFrame,
        ]);
        prims
    }
}

impl SkillProgram for PressOrTwist {
    fn next(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(p) = self.q.0.pop_front() {
            return Step::act(p);
        }
        let stage = self.stage;
        self.stage = SimpleStage::Finished;
        let p = self.inp.point;
        match stage {
            SimpleStage::Start if self.twist => {
                let s = &self.inp.scene;
                let yaw =
                    resolve_yaw(&self.inp.args, self.inp.object.as_ref(), s).unwrap_or(s.ee_yaw);
                self.yaw = Some(yaw);
                self.stage = SimpleStage::ApproachHigh;
                let high = [p[0], p[1], p[2] + 0.14];
                self.q.act([
                    grip(false, 8),
                    mv(high, Some(yaw), None, false, MotionLimits::default()),
                ])
            }
            SimpleStage::Start => {
                let axis = match self.inp.args.get("axis") {
                    None => Some([0.0, 0.0, -1.0]),
                    Some(v) => unit_json(Some(v)),
                };
                let Some(ax) = axis else {
                    return Step::fail("InvalidTarget", json!({}));
                };
                self.ax = ax;
                self.stage = SimpleStage::ApproachHigh;
                self.q.act([
                    grip(true, 8),
                    mv(
                        sub(p, scale(ax, 0.12)),
                        None,
                        None,
                        false,
                        MotionLimits::default(),
                    ),
                ])
            }
            SimpleStage::ApproachHigh => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("approach_high");
                };
                if !reached {
                    return motion_fault(stalled);
                }
                self.stage = SimpleStage::Act;
                let prims = self.act_moves();
                self.q.act(prims)
            }
            SimpleStage::Act => done(json!({ "ok": true })),
            SimpleStage::Finished => protocol_error("finished"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(args: Value) -> ContactInput {
        serde_json::from_value(json!({
            "point": [0.1, 0.0, 0.9],
            "object": null,
            "scene": {
                "table_z": 0.8, "gripper_max_width_m": 0.08, "home_yaw": 0.0,
                "ee_pos": [0.0, 0.0, 1.1], "ee_yaw": 0.0, "camera_xyz": null,
                "clusters": [], "wrist_servo_default": false, "held_object": null,
                "home_ee": [-0.1, 0.0, 1.1]
            },
            "args": args,
        }))
        .unwrap()
    }

    fn drive(prog: &mut dyn SkillProgram, face: [Option<f64>; 2]) -> Vec<Step> {
        let mut faces = face.into_iter();
        let mut ee = [0.0, 0.0, 1.1];
        let mut steps = vec![prog.next(None)];
        for _ in 0..80 {
            let Step::Do { primitive } = steps.last().unwrap() else {
                break;
            };
            let result = match primitive {
                Primitive::MoveTo { xyz, .. } => {
                    ee = *xyz;
                    PrimitiveResult::Motion {
                        reached: true,
                        stalled: false,
                    }
                }
                Primitive::FaceOffset { .. } => PrimitiveResult::Measured {
                    value: faces.next().flatten(),
                },
                _ => PrimitiveResult::Done,
            };
            let arm = ArmReading {
                ee_pos: ee,
                ee_yaw: 0.0,
                jaw_width_m: 0.02,
                ..Default::default()
            };
            steps.push(prog.next(Some(&Outcome { arm, result })));
        }
        steps
    }

    #[test]
    fn push_is_judged_by_face_travel() {
        let args = json!({ "target_xyz": [0.2, 0.0, 0.9], "tilt_deg": 0.0 });
        let steps = drive(
            &mut Push::new(input(args.clone())),
            [Some(0.0), Some(0.095)],
        );
        let Some(Step::Done { report }) = steps.last() else {
            panic!("{:?}", steps.last())
        };
        assert_eq!(report["ok"], json!(true));
        assert_eq!(report["stroke"]["complete"], json!(true));
        let steps = drive(&mut Push::new(input(args)), [Some(0.0), Some(0.02)]);
        let Some(Step::Done { report }) = steps.last() else {
            panic!()
        };
        assert_eq!(report["fault"]["kind"], json!("ObjectShortOfTarget"));
    }

    #[test]
    fn twist_splits_rotation_into_segments() {
        let steps = drive(
            &mut PressOrTwist::twist(input(json!({ "angle_rad": 1.5 }))),
            [None, None],
        );
        let yaws: Vec<f64> = steps
            .iter()
            .filter_map(|s| match s {
                Step::Do {
                    primitive: Primitive::MoveTo { wrist, limits, .. },
                } if limits.max_steps == Some(35) => wrist.yaw_rad,
                _ => None,
            })
            .collect();
        assert_eq!(yaws.len(), 3);
        assert!((yaws[2] - 1.5).abs() < 1e-12);
        assert!(matches!(steps.last(), Some(Step::Done { .. })));
    }

    #[test]
    fn pull_wrist_is_horizontal_into_the_drawer_and_closes_vertically() {
        let (yaw, tilt) = pull_wrist([0.0, 1.0, 0.0]);
        let (deg, dir) = tilt.expect("pull wrist is tilted to horizontal");
        assert!((deg - 90.0).abs() < 1e-12);
        // Fingers point along -ax = -y.
        assert!((dir + std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        // Closing vertical: yaw is the tilt direction mod pi (the branch verified in simulation).
        assert!((yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn pull_approaches_horizontally_then_strokes_along_the_axis() {
        let args = json!({ "pull_axis_hint": [0.0, 1.0, 0.0], "distance_m": 0.1 });
        let steps = drive(&mut Pull::new(input(args)), [Some(0.1), Some(0.0)]);
        let moves: Vec<[f64; 3]> = steps
            .iter()
            .filter_map(|s| match s {
                Step::Do {
                    primitive: Primitive::MoveTo { xyz, wrist, .. },
                } if wrist.tilt_deg.is_some() => Some(*xyz),
                _ => None,
            })
            .collect();
        // High point, then the standoff in front of the grasp point, then the grasp point.
        let (high, front, grasp) = (moves[0], moves[1], moves[2]);
        assert!((front[1] - grasp[1] - PULL_STANDOFF_M).abs() < 1e-9);
        assert!((front[2] - grasp[2]).abs() < 1e-9);
        assert!((high[2] - front[2] - PULL_LIFT_M).abs() < 1e-9);
        // The stroke runs in segments no longer than PULL_SEGMENT_M, all along the pull.
        // The final tilted move is clearance, not part of the stroke.
        let (clear, stroke) = moves.split_last().unwrap();
        let end = stroke.last().unwrap();
        assert!((clear[1] - end[1] - 0.06).abs() < 1e-6);
        assert!((clear[2] - end[2]).abs() < 1e-6);
        let seg: Vec<f64> = stroke[3..].windows(2).map(|w| w[1][1] - w[0][1]).collect();
        assert!(!seg.is_empty() && seg.iter().all(|d| *d > 0.0 && *d <= PULL_SEGMENT_M + 1e-9));
        assert!(matches!(steps.last(), Some(Step::Done { .. })));
    }

    #[test]
    fn failed_or_inaccurate_approach_never_closes() {
        for (reached, z) in [(false, 0.9), (true, 0.95)] {
            let mut pull = Pull::new(input(json!({})));
            pull.stage = PullStage::AtBar;
            let outcome = Outcome {
                arm: ArmReading {
                    ee_pos: [0.1, 0., z],
                    ..Default::default()
                },
                result: PrimitiveResult::Motion {
                    reached,
                    stalled: !reached,
                },
            };
            assert!(
                matches!(pull.next(Some(&outcome)),Step::Fail{fault,..} if fault["kind"]=="HandleNotReached")
            );
        }
    }

    #[test]
    fn empty_pinch_releases_without_pulling() {
        let mut pull = Pull::new(input(json!({})));
        pull.stage = PullStage::Grasped;
        let outcome = Outcome {
            arm: ArmReading {
                jaw_width_m: 0.0021,
                ..Default::default()
            },
            result: PrimitiveResult::Done,
        };
        assert!(matches!(
            pull.next(Some(&outcome)),
            Step::Do {
                primitive: Primitive::Grip { closed: false, .. }
            }
        ));
    }

    #[test]
    fn pull_without_axis_is_rejected() {
        assert!(matches!(
            Pull::new(input(json!({}))).next(None),
            Step::Fail { .. }
        ));
    }
}
