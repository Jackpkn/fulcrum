//! `screw_on`: put a held cap back on its bottle and screw it home, by feel.
//!
//! The reverse of `unscrew`, plus one precision step:
//! 1. Neck: the bottle's top band seen in depth (`MeasureCap`, the cap is off) gives the neck's axis and top.
//! 2. Land: the held cap is carried above the neck and lowered until it stalls on the thread crest.
//! 3. Thread start ("click"): the wrist turns backwards (counter-clockwise) in short rolls of the last joint.
//!    Resting unengaged, the cap's thread ridge rides the neck's ridge; when the two thread starts pass, the
//!    cap drops onto the thread. The drop is felt as the hand's height falling by more than the crest ride.
//! 4. Screw: the same joint-7 ratchet as `unscrew`, clockwise: twist, release, rise, unwind, regrip. Engaged,
//!    each twist lowers the hand by pitch x turns.
//! 5. Closed: a twist that turns the wrist but no longer lowers the cap (the cap has seated and the grip slips
//!    on it), then a tug that the thread holds (the hand comes up well short of the tug).
//!
//! Nothing here reads simulator state: heights come from the arm's own readings, the neck from depth.
//! Tolerances come from the measured cap, the measured pitch (when `thread_pitch_m` is passed, e.g. from an
//! earlier `unscrew`) or the statistics of the hand's own height readings.

use crate::skills::contact_program::{
    ContactInput, V3, arg_f, grip, home, limits, motion_fault, mv, round4,
};
use crate::skills::program::{
    ArmReading, MotionLimits, Outcome, Primitive, PrimitiveResult, SkillProgram, Step, wrap_angle,
};
use crate::skills::unscrew::{
    APPROACH_M, BLOCKED_FRAC, BOTTLE_MASS_ASSUMED_KG, CYCLE_RISE_FRAC, G_M_S2, MAX_CYCLES,
    MAX_UNWIND_SEGMENTS, SEARCH_WIDEN, TUG_FREE_FRAC, TUG_STEPS, TUG_TOL_FRAC, TWIST_SEGMENT_RAD,
    UNWIND_CLEAR_M, UNWIND_SEGMENT_RAD, UNWIND_TOL_RAD, WRIST_MARGIN_RAD, motion,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::f64::consts::TAU;

/// Samples per turn while searching for the thread start: enough to place the click within a sixteenth of a turn.
const CLICK_SAMPLES_PER_TURN: f64 = 16.0;
/// A drop is the click when it lies this many robust spreads (scaled MAD) above the crest ride so far.
const CLICK_SIGMAS: f64 = 3.0;
/// Crest-ride samples needed before a spread can be estimated (a median and a deviation need three values).
const CLICK_MIN_SAMPLES: usize = 3;
/// MAD to standard deviation for a normal spread.
const MAD_TO_SIGMA: f64 = 1.4826;
/// With the pitch known, the click is decided at the midpoint between no drop and the crest's drop (half a
/// pitch for a symmetric thread form).
const CREST_PITCH_FRAC: f64 = 0.5;
const CLICK_DECISION_FRAC: f64 = 0.5;

/// Does `drop` (hand height fall over the last roll, m) stand out as the thread-start click?
///
/// With a measured pitch: more than half the crest drop. Without one: more than `CLICK_SIGMAS` robust spreads
/// of the earlier height changes, and the largest change so far.
pub fn is_click(drop: f64, history: &[f64], pitch_hint: Option<f64>) -> bool {
    if drop <= 0.0 {
        return false;
    }
    if let Some(p) = pitch_hint {
        return drop > CLICK_DECISION_FRAC * CREST_PITCH_FRAC * p;
    }
    if history.len() < CLICK_MIN_SAMPLES {
        return false;
    }
    let spread = MAD_TO_SIGMA * mad(history);
    let largest = history.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    drop > CLICK_SIGMAS * spread && drop > largest
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn mad(v: &[f64]) -> f64 {
    let m = median(v);
    median(&v.iter().map(|x| (x - m).abs()).collect::<Vec<_>>())
}

/// Seated: the twist turned the wrist (`turned`, rad) but lowered the cap (`descent`, m) by well under the
/// thread's lead over that turn (`pitch`).
pub fn is_seated(turned: f64, descent: f64, pitch: f64) -> bool {
    turned > 0.0 && descent < CYCLE_RISE_FRAC * pitch * turned / TAU
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    Start,
    Perceived,
    Hovering,
    Prewound,
    Landed,
    ClickJudge,
    ScrewJudge,
    Released,
    Unwinding,
    Regripping,
    Gripped,
    Tugged,
    Retreated,
    Finished,
}

#[derive(Debug, Clone, Copy)]
struct Neck {
    top_z: f64,
    center: [f64; 2],
    radius_m: f64,
}

/// Contact-skill program `screw_on`. Each primitive's outcome resumes the stage that emitted it.
pub struct ScrewOn {
    inp: ContactInput,
    stage: Stage,
    pending: VecDeque<Primitive>,
    wait: Option<Stage>,
    ccw_travel: f64,
    cw_travel: f64,
    pitch_hint: Option<f64>,
    press_n: f64,
    cap_r: f64,
    cap_h: f64,
    bottom_below: f64,
    neck: Option<Neck>,
    /// Unwrapped wrist yaw (from measured arm readings) and the yaw when the skill started.
    yaw: f64,
    yaw_start: f64,
    arm_yaw_prev: f64,
    grip_local_xy: Option<[f64; 2]>,
    grip_now: V3,
    /// Hand height after the last roll (the hand rides on the cap).
    z_prev: f64,
    /// Height changes (falls, m) over the rolls before the click: the crest ride.
    ride: Vec<f64>,
    search_turned: f64,
    click_drop: Option<f64>,
    /// Engaged twists: (turned, descent), for the measured pitch.
    lead: Vec<(f64, f64)>,
    unengaged_fwd: f64,
    seg_start_yaw: f64,
    seg_cmd: f64,
    cycle_yaw0: f64,
    release_grip: V3,
    cycles: u32,
    unwind_segments: u32,
    unwind_step: f64,
    unwind_yaw0: f64,
    turns: f64,
    tug_z0: f64,
    seated: bool,
}

impl ScrewOn {
    pub fn new(inp: ContactInput) -> Self {
        let a = &inp.args;
        let held = inp.scene.held_object.as_ref().map(|o| o.half_extents);
        let he = held.unwrap_or([0.0; 3]);
        Self {
            stage: Stage::Start,
            pending: VecDeque::new(),
            wait: Some(Stage::Start),
            ccw_travel: arg_f(a, "wrist_ccw_travel_rad").unwrap_or(0.0),
            cw_travel: arg_f(a, "wrist_cw_travel_rad").unwrap_or(0.0),
            pitch_hint: arg_f(a, "thread_pitch_m").filter(|p| *p > 0.0),
            // A light press with the bottle's own weight: it keeps the cap on the crest so the hand follows the
            // click, and cannot lift the held bottle out of its holder.
            press_n: arg_f(a, "bottle_mass_kg").unwrap_or(BOTTLE_MASS_ASSUMED_KG) * G_M_S2,
            cap_r: arg_f(a, "held_radius_m").unwrap_or(he[0].max(he[1])),
            cap_h: arg_f(a, "held_height_m").unwrap_or(2.0 * he[2]),
            bottom_below: arg_f(a, "held_bottom_below_grip_m").unwrap_or(he[2]),
            neck: None,
            yaw: 0.0,
            yaw_start: 0.0,
            arm_yaw_prev: 0.0,
            grip_local_xy: None,
            grip_now: [0.0; 3],
            z_prev: 0.0,
            ride: Vec::new(),
            search_turned: 0.0,
            click_drop: None,
            lead: Vec::new(),
            unengaged_fwd: 0.0,
            seg_start_yaw: 0.0,
            seg_cmd: 0.0,
            cycle_yaw0: 0.0,
            release_grip: [0.0; 3],
            cycles: 0,
            unwind_segments: 0,
            unwind_step: 0.0,
            unwind_yaw0: 0.0,
            turns: 0.0,
            tug_z0: 0.0,
            seated: false,
            inp,
        }
    }

    fn go(&mut self, prims: Vec<Primitive>, wait: Stage) -> Step {
        let mut it = prims.into_iter();
        let first = it.next().expect("go requires at least one primitive");
        self.pending = it.collect();
        self.wait = Some(wait);
        Step::act(first)
    }

    fn track(&mut self, arm: ArmReading) {
        self.yaw += wrap_angle(arm.ee_yaw - self.arm_yaw_prev);
        self.arm_yaw_prev = arm.ee_yaw;
        self.grip_now = arm.grip_site_m.unwrap_or(arm.ee_pos);
        if let Some(g) = arm.grip_site_m {
            let (dx, dy) = (g[0] - arm.ee_pos[0], g[1] - arm.ee_pos[1]);
            let (s, c) = arm.ee_yaw.sin_cos();
            self.grip_local_xy = Some([c * dx + s * dy, -s * dx + c * dy]);
        }
    }

    /// EE target that puts the grip site at `grip` when the wrist is at the unwrapped yaw `yaw`.
    fn ee_xyz(&self, grip: V3, yaw: f64) -> V3 {
        let Some([lx, ly]) = self.grip_local_xy else {
            return grip;
        };
        let theta = self.arm_yaw_prev + (yaw - self.yaw);
        let (s, c) = theta.sin_cos();
        [
            grip[0] - (c * lx - s * ly),
            grip[1] - (s * lx + c * ly),
            grip[2],
        ]
    }

    fn ccw_room(&self) -> f64 {
        (self.yaw_start + self.ccw_travel - WRIST_MARGIN_RAD - self.yaw).max(0.0)
    }

    fn cw_room(&self) -> f64 {
        (self.yaw - (self.yaw_start - self.cw_travel) - WRIST_MARGIN_RAD).max(0.0)
    }

    /// Thread lead per turn: the hint, else measured from the engaged twists so far.
    fn pitch(&self) -> Option<f64> {
        if self.pitch_hint.is_some() {
            return self.pitch_hint;
        }
        let (turned, fell): (f64, f64) = self
            .lead
            .iter()
            .fold((0.0, 0.0), |a, (t, d)| (a.0 + t, a.1 + d));
        (turned >= TWIST_SEGMENT_RAD && fell > 0.0).then(|| fell * TAU / turned)
    }

    fn fail(&self, kind: &str, extra: Value) -> Step {
        let mut fault = json!({ "kind": kind, "cycles": self.cycles, "turns": round4(self.turns) });
        if let (Some(f), Value::Object(e)) = (fault.as_object_mut(), extra) {
            f.extend(e);
        }
        Step::Fail {
            fault,
            report: Value::Null,
        }
    }

    fn protocol(&self) -> Step {
        Step::fail(
            "ProtocolError",
            json!({ "stage": format!("{:?}", self.stage) }),
        )
    }

    fn start(&mut self) -> Step {
        let Some(obj) = self.inp.object.as_ref() else {
            return Step::fail("InvalidTarget", json!({ "reason": "no bottle view" }));
        };
        if self.ccw_travel + self.cw_travel <= 0.0 {
            return Step::fail(
                "InvalidTarget",
                json!({ "reason": "wrist_ccw_travel_rad and wrist_cw_travel_rad are required" }),
            );
        }
        if self.cap_r <= 0.0 || self.cap_h <= 0.0 {
            return Step::fail("InvalidTarget", json!({ "reason": "no held cap" }));
        }
        let p = self.inp.point;
        let search = SEARCH_WIDEN * obj.half_extents[0].max(obj.half_extents[1]);
        self.go(
            vec![Primitive::MeasureCap {
                center_xy: [p[0], p[1]],
                search_radius_m: search,
            }],
            Stage::Perceived,
        )
    }

    fn perceived(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        let PrimitiveResult::Cap {
            top_z: Some(top),
            center: Some(center),
            radius_m,
            ..
        } = out.result
        else {
            return Step::fail("NeckNotFound", json!({}));
        };
        if out.arm.jaw_width_m < self.cap_r {
            return Step::fail(
                "CapNotHeld",
                json!({ "jaw_width_m": round4(out.arm.jaw_width_m) }),
            );
        }
        self.arm_yaw_prev = out.arm.ee_yaw;
        self.yaw = out.arm.ee_yaw;
        self.yaw_start = self.yaw;
        self.track(out.arm);
        self.neck = Some(Neck {
            top_z: top,
            center,
            radius_m: radius_m.unwrap_or(0.0),
        });
        // Wind clockwise now, in free air, just enough that the backward search for the thread start has a full
        // turn of counter-clockwise travel (or all the wrist has).
        let wind = (TAU - self.ccw_room()).clamp(0.0, self.cw_room());
        if wind <= UNWIND_TOL_RAD {
            return self.prewound(o);
        }
        self.go(
            vec![Primitive::WristRoll {
                delta_yaw_rad: -wind,
                press_n: 0.0,
            }],
            Stage::Prewound,
        )
    }

    /// Radial play between the held cap's skirt and the measured neck: the cap drops over the neck only if the
    /// hand puts it within this of the neck's axis, so it is the placement tolerance.
    fn skirt_play(&self, n: Neck) -> f64 {
        self.cap_r - n.radius_m
    }

    fn placed(&self, n: Neck, z: f64, stall: bool, max_steps: Option<u32>) -> Primitive {
        let target = [n.center[0], n.center[1], z];
        mv(
            self.ee_xyz(target, self.yaw),
            Some(self.yaw),
            None,
            stall,
            MotionLimits {
                max_steps,
                tol_m: Some(self.skirt_play(n)),
                ..Default::default()
            },
        )
    }

    /// Wound: carry the cap over the neck, centred to within the skirt's play, one held-cap height above it.
    fn prewound(&mut self, o: Option<&Outcome>) -> Step {
        let (Some(out), Some(n)) = (o, self.neck) else {
            return self.protocol();
        };
        self.track(out.arm);
        if self.skirt_play(n) <= 0.0 {
            return Step::fail(
                "CapDoesNotFitNeck",
                json!({ "cap_radius_m": round4(self.cap_r), "neck_radius_m": round4(n.radius_m) }),
            );
        }
        let hover = self.placed(n, n.top_z + self.bottom_below + self.cap_h, false, None);
        self.go(vec![hover], Stage::Hovering)
    }

    /// Lower the cap onto the neck until it stalls on the thread crest.
    fn hovering(&mut self, o: Option<&Outcome>) -> Step {
        let (Some((reached, stalled)), Some(out), Some(n)) = (motion(o), o, self.neck) else {
            return self.protocol();
        };
        if !reached {
            return motion_fault(stalled);
        }
        self.track(out.arm);
        // Aim a held-cap height below contact: the move stalls when the cap lands.
        let down = self.placed(n, n.top_z + self.bottom_below - self.cap_h, true, None);
        self.go(vec![down], Stage::Landed)
    }

    fn landed(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        self.track(out.arm);
        self.z_prev = out.arm.ee_pos[2];
        self.click_step()
    }

    /// One backward roll of the thread-start search, or on to screwing once a turn (or the wrist) is spent.
    fn click_step(&mut self) -> Step {
        let room = self.ccw_room();
        if self.click_drop.is_some() || self.search_turned >= TAU || room <= UNWIND_TOL_RAD {
            // Without a felt click, the forward turn engages when the starts meet (felt as the same drop).
            self.cycle_yaw0 = self.yaw;
            return self.screw_step();
        }
        let step = room
            .min(TAU / CLICK_SAMPLES_PER_TURN)
            .min(TAU - self.search_turned);
        self.seg_start_yaw = self.yaw;
        self.go(
            vec![Primitive::WristRoll {
                delta_yaw_rad: step,
                press_n: self.press_n,
            }],
            Stage::ClickJudge,
        )
    }

    fn click_judge(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        self.track(out.arm);
        let z = out.arm.ee_pos[2];
        let drop = self.z_prev - z;
        self.z_prev = z;
        let turned = self.yaw - self.seg_start_yaw;
        self.search_turned += turned.abs();
        self.turns += turned.abs() / TAU;
        if is_click(drop, &self.ride, self.pitch_hint) {
            self.click_drop = Some(drop);
        } else {
            self.ride.push(drop);
        }
        if turned < BLOCKED_FRAC * (TAU / CLICK_SAMPLES_PER_TURN).min(1.0)
            && self.click_drop.is_none()
        {
            // The wrist did not turn: its travel is over. Screw forward from here.
            self.search_turned = TAU;
        }
        self.click_step()
    }

    /// The next clockwise twist within the wrist's travel, or a regrip cycle when it is spent.
    fn screw_step(&mut self) -> Step {
        let room = self.cw_room();
        if room <= UNWIND_TOL_RAD {
            return self.release();
        }
        let delta = room.min(TWIST_SEGMENT_RAD);
        self.seg_start_yaw = self.yaw;
        self.seg_cmd = delta;
        self.go(
            vec![Primitive::WristRoll {
                delta_yaw_rad: -delta,
                press_n: self.press_n,
            }],
            Stage::ScrewJudge,
        )
    }

    fn screw_judge(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        let stalled = matches!(out.result, PrimitiveResult::Motion { stalled: true, .. });
        self.track(out.arm);
        let z = out.arm.ee_pos[2];
        let descent = self.z_prev - z;
        self.z_prev = z;
        let turned = (self.seg_start_yaw - self.yaw).max(0.0);
        self.turns += turned / TAU;
        let blocked = stalled || turned < BLOCKED_FRAC * self.seg_cmd;
        // Turned since this grip was taken: a twist blocked on a fresh grip meets the cap, not the wrist's limit.
        let fresh_grip = (self.cycle_yaw0 - self.yaw).max(0.0) <= BLOCKED_FRAC * self.seg_cmd;
        if self.click_drop.is_none() {
            // Not engaged yet: the forward turn rides the crest until the starts meet, felt as the click.
            if is_click(descent, &self.ride, self.pitch_hint) {
                self.click_drop = Some(descent);
            } else {
                self.ride.push(descent);
                self.unengaged_fwd += turned;
                if self.unengaged_fwd > TAU + TWIST_SEGMENT_RAD || (blocked && fresh_grip) {
                    return self.fail(
                        "ThreadNotEngaged",
                        json!({ "turned_rad": round4(self.unengaged_fwd) }),
                    );
                }
                if blocked {
                    return self.release();
                }
            }
            return self.screw_step();
        }
        if blocked && fresh_grip {
            // The fresh grip cannot turn the cap: it is home.
            self.seated = true;
            return self.tug();
        }
        if blocked {
            // The wrist met its limit before the estimate said: regrip.
            return self.release();
        }
        if let Some(p) = self.pitch() {
            if is_seated(turned, descent, p) {
                self.seated = true;
                return self.tug();
            }
        }
        self.lead.push((turned, descent.max(0.0)));
        self.screw_step()
    }

    /// End of the wrist's clockwise travel: open, rise clear of the cap, unwind, regrip where it was released.
    fn release(&mut self) -> Step {
        self.cycles += 1;
        if self.cycles > MAX_CYCLES {
            return self.fail("CycleBudgetExhausted", json!({}));
        }
        self.unwind_segments = 0;
        self.unwind_step = 0.0;
        self.release_grip = self.grip_now;
        let up = [
            self.grip_now[0],
            self.grip_now[1],
            self.grip_now[2] + UNWIND_CLEAR_M,
        ];
        self.go(
            vec![
                grip(false, 8),
                mv(
                    self.ee_xyz(up, self.yaw),
                    Some(self.yaw),
                    None,
                    false,
                    MotionLimits::default(),
                ),
            ],
            Stage::Released,
        )
    }

    fn unwinding(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(o) = o {
            self.track(o.arm);
        }
        let target = self.cycle_yaw0;
        let progress = self.yaw - self.unwind_yaw0;
        let stuck =
            self.unwind_step.abs() > 1e-3 && progress.abs() < BLOCKED_FRAC * self.unwind_step.abs();
        if (self.yaw - target).abs() <= UNWIND_TOL_RAD || stuck {
            let down = self.release_grip;
            return self.go(
                vec![mv(
                    self.ee_xyz(down, self.yaw),
                    Some(self.yaw),
                    None,
                    true,
                    limits(Some(60), None),
                )],
                Stage::Regripping,
            );
        }
        self.unwind_segments += 1;
        if self.unwind_segments > MAX_UNWIND_SEGMENTS {
            return self.fail(
                "WristRangeExhausted",
                json!({ "yaw_rad": round4(self.yaw) }),
            );
        }
        let step = (target - self.yaw).clamp(-UNWIND_SEGMENT_RAD, UNWIND_SEGMENT_RAD);
        self.unwind_step = step;
        self.unwind_yaw0 = self.yaw;
        self.go(
            vec![Primitive::WristRoll {
                delta_yaw_rad: step,
                press_n: 0.0,
            }],
            Stage::Unwinding,
        )
    }

    fn gripped(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        if out.arm.jaw_width_m < self.cap_r {
            return Step::fail(
                "CapMissed",
                json!({ "jaw_width_m": round4(out.arm.jaw_width_m) }),
            );
        }
        self.track(out.arm);
        self.z_prev = out.arm.ee_pos[2];
        self.cycle_yaw0 = self.yaw;
        self.screw_step()
    }

    /// Closed test by feel: try to raise the gripped cap by its radius. A thread holding the cap lets the hand
    /// come up only by the holder's give; a cap off its thread comes up with the hand.
    fn tug(&mut self) -> Step {
        self.tug_z0 = self.grip_now[2];
        let up = [
            self.grip_now[0],
            self.grip_now[1],
            self.grip_now[2] + self.cap_r,
        ];
        self.go(
            vec![mv(
                self.ee_xyz(up, self.yaw),
                Some(self.yaw),
                None,
                true,
                MotionLimits {
                    max_steps: Some(TUG_STEPS),
                    tol_m: Some(TUG_TOL_FRAC * self.cap_r),
                    ..Default::default()
                },
            )],
            Stage::Tugged,
        )
    }

    fn tugged(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        self.track(out.arm);
        let risen = self.grip_now[2] - self.tug_z0;
        if risen >= TUG_FREE_FRAC * self.cap_r {
            return self.fail("CapNotEngaged", json!({ "tug_rise_m": round4(risen) }));
        }
        let Some(n) = self.neck else {
            return self.protocol();
        };
        let clear = [
            self.grip_now[0],
            self.grip_now[1],
            n.top_z + self.cap_h + APPROACH_M,
        ];
        self.go(
            vec![
                grip(false, 10),
                mv(
                    self.ee_xyz(clear, self.yaw),
                    Some(self.yaw),
                    None,
                    false,
                    MotionLimits::default(),
                ),
            ],
            Stage::Retreated,
        )
    }

    fn finished(&self) -> Step {
        Step::Done {
            report: json!({
                "ok": true,
                "closed": self.seated,
                "cycles": self.cycles,
                "turns": round4(self.turns),
                "click_drop_m": self.click_drop.map(round4),
                "pitch_m": self.pitch().map(round4),
            }),
        }
    }

    fn resume(&mut self, stage: Stage, o: Option<&Outcome>) -> Step {
        self.stage = stage;
        match stage {
            Stage::Start => self.start(),
            Stage::Perceived => self.perceived(o),
            Stage::Hovering => self.hovering(o),
            Stage::Prewound => self.prewound(o),
            Stage::Landed => self.landed(o),
            Stage::ClickJudge => self.click_judge(o),
            Stage::ScrewJudge => self.screw_judge(o),
            Stage::Released => self.unwinding(o),
            Stage::Unwinding => self.unwinding(o),
            Stage::Regripping => self.go(vec![grip(true, 16)], Stage::Gripped),
            Stage::Gripped => self.gripped(o),
            Stage::Tugged => self.tugged(o),
            Stage::Retreated => {
                let scene = self.inp.scene.clone();
                self.go(
                    vec![home(&scene, false), Primitive::RecordFrame],
                    Stage::Finished,
                )
            }
            Stage::Finished => self.finished(),
        }
    }
}

impl SkillProgram for ScrewOn {
    fn next(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(p) = self.pending.pop_front() {
            return Step::act(p);
        }
        match self.wait.take() {
            Some(stage) => self.resume(stage, o),
            None => self.protocol(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_with_known_pitch_is_half_the_crest_drop() {
        let pitch = 0.004;
        assert!(!is_click(0.0009, &[], Some(pitch)));
        assert!(is_click(0.0011, &[], Some(pitch)));
        assert!(!is_click(-0.002, &[], Some(pitch)));
    }

    #[test]
    fn click_without_pitch_stands_out_of_the_crest_ride() {
        let ride = [1e-5, -2e-5, 1.5e-5, -1e-5];
        assert!(
            !is_click(0.002, &ride[..2], None),
            "too few samples to judge"
        );
        assert!(is_click(0.002, &ride, None));
        assert!(
            !is_click(2.5e-5, &ride, None),
            "within the ride's own wobble"
        );
    }

    #[test]
    fn seated_when_a_turn_no_longer_lowers_the_cap() {
        let pitch = 0.004;
        let seg = TWIST_SEGMENT_RAD;
        assert!(!is_seated(seg, pitch * seg / TAU, pitch));
        assert!(is_seated(seg, 0.0, pitch));
        assert!(!is_seated(0.0, 0.0, pitch), "no turn, no verdict");
    }
}
