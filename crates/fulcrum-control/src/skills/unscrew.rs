//! `unscrew`: remove a threaded cap with one arm, using contact and torque physics only.
//!
//! The cap is gripped from above and pressed down; the wrist then turns counter-clockwise in segments,
//! each a joint-space roll of the last joint (`Primitive::WristRoll`), so the hand stays put while it turns.
//! Every segment is judged from three measurements: the cap's top height (the thread raises the cap by
//! its pitch per turn), the wrist's external moment about the vertical (the thread's resisting torque,
//! from joint torques and the Jacobian), and the wrist yaw actually reached.
//!
//! Physics used by the decisions:
//! - Base friction: the bottle is held by `mu (m g + F) r_eff` of torque, with `r_eff = 2/3 R` for a
//!   uniform disc (`F` is the downward preload, `R` the body radius measured from the points). When the
//!   thread torque exceeds that, the bottle spins with the cap and the cap does not rise.
//! - Required preload: `F = safety * T_thread / (mu r_eff) - m g`. The thread torque is only known as a
//!   bound until it is measured, so escalation uses the torque the base actually yielded at.
//! - Ratchet: the wrist can turn only within its joint limits (read from the robot model), so the turn
//!   is repeated as release, unwind, regrasp, twist.
//! - Open (felt, not seen): after each twist cycle the hand tugs the held cap up by one cap radius. On the
//!   thread the bottle and its holder act as a spring in series with the hand, so the hand rises about half
//!   the tug; a free cap lets it rise nearly all of it (`TUG_FREE_FRAC`). Then lift and place the cap
//!   beside the bottle.
//!
//! Assumptions (stated; passed in or set here): table sliding friction `TABLE_MU_ASSUMED` (the same
//! value the sim uses) and bottle mass `BOTTLE_MASS_ASSUMED_KG` (not weighed before it is lifted).
//! Thread torque is taken as independent of axial load (Coulomb thread friction).

use crate::skills::contact_program::{
    ContactInput, V3, arg_f, grip, home, limits, motion_fault, mv, round4,
};
use crate::skills::program::{
    ArmReading, MotionLimits, Outcome, Primitive, PrimitiveResult, SkillProgram, Step, wrap_angle,
};
use nalgebra::{DMatrix, DVector};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::f64::consts::TAU;

const G_M_S2: f64 = 9.81;
pub const TABLE_MU_ASSUMED: f64 = 1.0;
pub const BOTTLE_MASS_ASSUMED_KG: f64 = 0.5;
/// Design margin on the required preload (the base must beat the thread with room to spare).
pub const PRELOAD_SAFETY: f64 = 1.5;
const TWIST_SEGMENT_RAD: f64 = 0.6;
/// Unwind roll per segment: under half a turn, so the wrapped wrist yaw is tracked without ambiguity.
const UNWIND_SEGMENT_RAD: f64 = 1.5;
/// Stop the wrist this far short of its joint limit, so the next ratchet step has room.
const WRIST_MARGIN_RAD: f64 = 0.15;
/// Commanded yaw tolerance when unwinding: the unwind is done once the wrist is this close to its start.
const UNWIND_TOL_RAD: f64 = 0.02;
const MAX_UNWIND_SEGMENTS: u32 = 40;
const MAX_CYCLES: u32 = 10;
const MAX_SLIPS: u32 = 2;
const MAX_SPINS: u32 = 6;
const APPROACH_M: f64 = 0.10;
/// Clearance above the grasp point while the open hand unwinds (the hand must not drag on the cap).
const UNWIND_CLEAR_M: f64 = 0.03;
/// Judged over a whole ratchet cycle: the thread must rise at least this fraction of pitch x turns.
const CYCLE_RISE_FRAC: f64 = 0.25;
/// Force loop on the press: each segment moves the press depth by this share of the force error over stiffness.
const PRESS_GAIN: f64 = 0.5;
/// A segment that turns less than this share of its command has met the wrist's joint limit.
const BLOCKED_FRAC: f64 = 0.1;
/// The base has yielded when its moment reads at its capacity (within this measurement tolerance).
const BASE_YIELD_FRAC: f64 = 0.9;
/// Open test: the hand must come up at least this share of the tug (the cap's radius) for the cap to be free.
/// With the thread engaged, the tugging arm pulls against the holder (bottle in the other hand, or the table)
/// in series: a holder as stiff as the arm lets the hand reach about half the tug. A free cap lets it reach
/// nearly all of it (short only by the cap's weight over the arm's stiffness).
const TUG_FREE_FRAC: f64 = 0.8;
const TUG_STEPS: u32 = 20;
/// Arrival tolerance of the tug, as a share of the tug height: well inside the free/engaged margin.
const TUG_TOL_FRAC: f64 = 0.05;
/// The tag's half extents come from one partial view (biased toward the camera) and a holding grasp can
/// nudge the bottle: the cap is searched this much wider than them.
const SEARCH_WIDEN: f64 = 1.5;

/// Uniform-disc effective radius of the bottle base.
pub fn disc_radius_m(body_radius_m: f64) -> f64 {
    2.0 / 3.0 * body_radius_m
}

/// Torque the bottle base can hold: `mu (m g + F) r_eff`.
pub fn base_capacity_nm(mu: f64, mass_kg: f64, preload_n: f64, body_radius_m: f64) -> f64 {
    mu * (mass_kg * G_M_S2 + preload_n) * disc_radius_m(body_radius_m)
}

/// Downward preload that lets the base hold thread torque `torque_nm` with the design margin.
pub fn required_preload_n(torque_nm: f64, mu: f64, mass_kg: f64, body_radius_m: f64) -> f64 {
    (PRELOAD_SAFETY * torque_nm / (mu * disc_radius_m(body_radius_m)) - mass_kg * G_M_S2).max(0.0)
}

/// Environment wrench on the hand, `[f_xyz, m_xyz]`, from external joint torques (least squares).
pub fn env_wrench(tau: &[f64], jacobian: &[f64]) -> Option<[f64; 6]> {
    let dof = tau.len();
    if dof == 0 || jacobian.len() != 6 * dof {
        return None;
    }
    let jac = DMatrix::from_row_slice(6, dof, jacobian);
    let w = jac
        .transpose()
        .svd(true, true)
        .solve(&DVector::from_column_slice(tau), 1e-9)
        .ok()?;
    Some([w[0], w[1], w[2], w[3], w[4], w[5]])
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    Start,
    Perceived,
    Approached,
    Descended,
    Reperceived,
    Recentred,
    Unwinding,
    Regripping,
    Gripped,
    Pressed,
    SegmentCap,
    SegmentJudge,
    Tugged,
    Lifted,
    Carried,
    Placed,
    Opened,
    Retreated,
    Finished,
}

#[derive(Debug, Clone, Copy)]
struct CapView {
    top_z: f64,
    center: [f64; 2],
    radius_m: f64,
    body_radius_m: f64,
}

/// Contact-skill program `unscrew`. Each primitive's outcome resumes the stage that emitted it.
pub struct Unscrew {
    inp: ContactInput,
    stage: Stage,
    pending: VecDeque<Primitive>,
    wait: Option<Stage>,
    mu: f64,
    mass_kg: f64,
    kp_n_per_m: Option<f64>,
    /// Hand yaw the wrist can add from the start, to its roll joint's limit (from the robot model).
    ccw_travel: Option<f64>,
    yaw_start: f64,
    max_cycles: u32,
    search_r: f64,
    cap: Option<CapView>,
    top0: f64,
    top: f64,
    grasp_z: f64,
    press_xyz: V3,
    /// Grip site relative to the EE site, in the arm's yaw frame (xy); None until the platform reports it.
    grip_local_xy: Option<[f64; 2]>,
    preload_n: f64,
    /// Unwrapped wrist yaw in the joint-limit frame, tracked from measured arm readings.
    yaw: f64,
    arm_yaw_prev: f64,
    /// Hand height (the hand rides on the cap, so this rises with the cap), read by feel and not by depth.
    ee_z_start: f64,
    ee_z_now: f64,
    /// Hand height and wrist yaw when the current ratchet cycle began.
    cycle_z0: f64,
    cycle_yaw0: f64,
    seg_start_yaw: f64,
    seg_target_yaw: f64,
    /// The last segment did not turn the wrist: its joint limit is reached (the travel is over).
    wrist_blocked: bool,
    seg_turned: f64,
    peak_nm: f64,
    last_moment_nm: f64,
    pitch_m: Option<f64>,
    turns: f64,
    cycles: u32,
    slips: u32,
    spins: u32,
    unwind_segments: u32,
    /// Last unwind command and the yaw before it, to detect an unwind that stops making progress.
    unwind_step: f64,
    unwind_yaw0: f64,
    press_measured_n: f64,
    /// The bottle is held by another arm, so the base cannot spin under the thread and friction with the table
    /// is not what resists the thread torque.
    body_held: bool,
    open_confirmed: bool,
    /// Grip-point height when the open test (tug) began, and at the last arm reading.
    tug_z0: f64,
    grip_z_now: f64,
    /// The cycle just ended turned without rising (its rise): a slip unless the tug finds the cap free.
    cycle_stuck: Option<f64>,
}

impl Unscrew {
    pub fn new(inp: ContactInput) -> Self {
        let a = &inp.args;
        Self {
            stage: Stage::Start,
            pending: VecDeque::new(),
            wait: Some(Stage::Start),
            mu: arg_f(a, "table_mu").unwrap_or(TABLE_MU_ASSUMED),
            mass_kg: arg_f(a, "bottle_mass_kg").unwrap_or(BOTTLE_MASS_ASSUMED_KG),
            kp_n_per_m: arg_f(a, "press_stiffness_n_per_m"),
            ccw_travel: arg_f(a, "wrist_ccw_travel_rad"),
            yaw_start: 0.0,
            max_cycles: arg_f(a, "max_cycles").map_or(MAX_CYCLES, |v| v as u32),
            search_r: 0.0,
            cap: None,
            top0: 0.0,
            top: 0.0,
            grasp_z: 0.0,
            press_xyz: [0.0; 3],
            grip_local_xy: None,
            preload_n: 0.0,
            yaw: 0.0,
            arm_yaw_prev: 0.0,
            ee_z_start: 0.0,
            ee_z_now: 0.0,
            cycle_z0: 0.0,
            cycle_yaw0: 0.0,
            seg_start_yaw: 0.0,
            seg_target_yaw: 0.0,
            wrist_blocked: false,
            seg_turned: 0.0,
            peak_nm: 0.0,
            last_moment_nm: 0.0,
            pitch_m: None,
            turns: 0.0,
            cycles: 0,
            slips: 0,
            spins: 0,
            unwind_segments: 0,
            unwind_step: 0.0,
            unwind_yaw0: 0.0,
            press_measured_n: 0.0,
            body_held: a
                .get("body_held")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            open_confirmed: false,
            tug_z0: 0.0,
            grip_z_now: 0.0,
            cycle_stuck: None,
            inp,
        }
    }

    /// Emit the first of `prims`; the outcome of the last one resumes `wait`.
    fn go(&mut self, prims: Vec<Primitive>, wait: Stage) -> Step {
        let mut it = prims.into_iter();
        let first = it.next().expect("go requires at least one primitive");
        self.pending = it.collect();
        self.wait = Some(wait);
        Step::act(first)
    }

    /// Signed wrist-yaw change since the last measured arm reading; keeps `self.yaw` unwrapped.
    fn track(&mut self, arm: ArmReading) {
        self.yaw += wrap_angle(arm.ee_yaw - self.arm_yaw_prev);
        self.arm_yaw_prev = arm.ee_yaw;
        self.grip_z_now = arm.grip_site_m.map_or(arm.ee_pos[2], |g| g[2]);
        if let Some(g) = arm.grip_site_m {
            // The grip site is off the EE axis: a wrist yaw sweeps it, so the offset is kept to correct targets.
            let (dx, dy) = (g[0] - arm.ee_pos[0], g[1] - arm.ee_pos[1]);
            let (s, c) = arm.ee_yaw.sin_cos();
            self.grip_local_xy = Some([c * dx + s * dy, -s * dx + c * dy]);
        }
    }

    /// EE target that puts the grip site at `grip` (xy) when the wrist is at the unwrapped yaw `yaw`.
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

    fn grasp_xyz(&self, c: CapView) -> V3 {
        self.ee_xyz([c.center[0], c.center[1], self.grasp_z], self.yaw)
    }

    /// Where the cap is set down on the bottle's +y ("left") side: its centre a body radius plus two cap
    /// diameters out, room for the cap and the fingers around it (closer, the hand clips the bottle on the
    /// way down and topples it).
    fn left_xy(c: CapView) -> [f64; 2] {
        [
            c.center[0],
            c.center[1] + c.body_radius_m + 4.0 * c.radius_m,
        ]
    }

    /// Hand yaw still available for a counter-clockwise twist (the model's travel, less a margin).
    fn ccw_room(&self) -> f64 {
        self.ccw_travel.map_or(0.0, |t| {
            (self.yaw_start + t - WRIST_MARGIN_RAD - self.yaw).max(0.0)
        })
    }

    fn fail_stage(&self, kind: &str, extra: Value) -> Step {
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
            return Step::fail("InvalidTarget", json!({ "reason": "no object view" }));
        };
        if self.ccw_travel.is_none() || self.kp_n_per_m.is_none() {
            return Step::fail(
                "InvalidTarget",
                json!({ "reason": "wrist_ccw_travel_rad and press_stiffness_n_per_m are required" }),
            );
        }
        let p = self.inp.point;
        self.search_r = SEARCH_WIDEN * obj.half_extents[0].max(obj.half_extents[1]);
        self.go(
            vec![Primitive::MeasureCap {
                center_xy: [p[0], p[1]],
                search_radius_m: self.search_r,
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
            radius_m: Some(radius_m),
            body_radius_m: Some(body_radius_m),
        } = out.result
        else {
            return Step::fail("CapNotFound", json!({}));
        };
        let cap = CapView {
            top_z: top,
            center,
            radius_m,
            body_radius_m,
        };
        self.cap = Some(cap);
        self.top0 = top;
        self.top = top;
        self.grasp_z = top - radius_m;
        self.arm_yaw_prev = out.arm.ee_yaw;
        self.yaw = out.arm.ee_yaw;
        self.yaw_start = self.yaw;
        self.go(
            vec![
                grip(false, 8),
                mv(
                    [center[0], center[1], top + APPROACH_M],
                    Some(self.yaw),
                    None,
                    false,
                    MotionLimits::default(),
                ),
            ],
            Stage::Approached,
        )
    }

    fn approached(&mut self, o: Option<&Outcome>) -> Step {
        let (Some((reached, stalled)), Some(c)) = (motion(o), self.cap) else {
            return self.protocol();
        };
        if !reached {
            return motion_fault(stalled);
        }
        let xyz = self.grasp_xyz(c);
        self.go(
            vec![mv(xyz, Some(self.yaw), None, true, MotionLimits::default())],
            Stage::Descended,
        )
    }

    fn descended(&mut self, o: Option<&Outcome>) -> Step {
        let Some((reached, stalled)) = motion(o) else {
            return self.protocol();
        };
        if !reached {
            return motion_fault(stalled);
        }
        self.go(vec![grip(true, 16)], Stage::Gripped)
    }

    /// Start a new grip cycle: count it against the budget, then release the cap and unwind the wrist.
    fn regrasp(&mut self) -> Step {
        self.cycles += 1;
        if self.cycles > self.max_cycles {
            return self.fail_stage("CycleBudgetExhausted", json!({}));
        }
        self.unwind_segments = 0;
        self.unwind_step = 0.0;
        // Open the jaws and rise well clear of the cap: the bottle may have moved during the twists, so the
        // cap is seen again from above before the hand returns to it.
        let Some(c) = self.cap else {
            return self.protocol();
        };
        let up = self.ee_xyz([c.center[0], c.center[1], self.top0 + APPROACH_M], self.yaw);
        self.go(
            vec![
                grip(false, 8),
                mv(up, Some(self.yaw), None, false, MotionLimits::default()),
            ],
            Stage::Reperceived,
        )
    }

    /// Re-measure the cap from above (the bottle may have slid). Keeps the last estimate if it is not seen.
    fn reperceive(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        self.track(out.arm);
        let Some(c) = self.cap else {
            return self.protocol();
        };
        self.go(
            vec![Primitive::MeasureCap {
                center_xy: c.center,
                search_radius_m: self.search_r,
            }],
            Stage::Recentred,
        )
    }

    fn recentred(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        let Some(mut c) = self.cap else {
            return self.protocol();
        };
        if let PrimitiveResult::Cap {
            top_z: Some(top),
            center: Some(center),
            ..
        } = out.result
        {
            c.center = center;
            c.top_z = top;
            self.cap = Some(c);
            self.top = top;
            self.grasp_z = top - c.radius_m;
        }
        // Whether the cap is free is decided by the tug at the end of the cycle (by feel), not by this view.
        if self.open_confirmed {
            let xyz = self.grasp_xyz(c);
            return self.go(
                vec![mv(xyz, Some(self.yaw), None, true, limits(Some(60), None))],
                Stage::Regripping,
            );
        }
        let clear = self.ee_xyz(
            [c.center[0], c.center[1], self.grasp_z + UNWIND_CLEAR_M],
            self.yaw,
        );
        self.go(
            vec![mv(
                clear,
                Some(self.yaw),
                None,
                false,
                MotionLimits::default(),
            )],
            Stage::Unwinding,
        )
    }

    /// Unwind the wrist to its ratchet start with the jaws open, in segments shorter than pi.
    fn unwinding(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(o) = o {
            self.track(o.arm);
        }
        let Some(c) = self.cap else {
            return self.protocol();
        };
        // Back to where this ratchet cycle began: the arm has already reached that yaw.
        let target = self.cycle_yaw0;
        let progress = self.yaw - self.unwind_yaw0;
        let stalled =
            self.unwind_step.abs() > 1e-3 && progress.abs() < BLOCKED_FRAC * self.unwind_step.abs();
        if (self.yaw - target).abs() <= UNWIND_TOL_RAD || stalled {
            let xyz = self.grasp_xyz(c);
            return self.go(
                vec![mv(xyz, Some(self.yaw), None, true, limits(Some(60), None))],
                Stage::Regripping,
            );
        }
        self.unwind_segments += 1;
        if self.unwind_segments > MAX_UNWIND_SEGMENTS {
            return self.fail_stage(
                "WristRangeExhausted",
                json!({ "yaw_rad": round4(self.yaw) }),
            );
        }
        // Back in rolls about the hand's own axis: the open jaws stay centred on the cap instead of sweeping
        // into it (a Cartesian yaw drags the fingers around the cap and unturns it). Each roll stays under
        // half a turn so the wrapped yaw readings unwrap unambiguously.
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

    /// Back at the cycle's start, lowered onto the grasp point: close the jaws again.
    fn regripping(&mut self) -> Step {
        self.go(vec![grip(true, 16)], Stage::Gripped)
    }

    /// Gripped: check the jaws hold the cap, then press at the current preload and weigh the press.
    fn gripped(&mut self, o: Option<&Outcome>) -> Step {
        let (Some(out), Some(c)) = (o, self.cap) else {
            return self.protocol();
        };
        if out.arm.jaw_width_m < c.radius_m {
            return Step::fail(
                "CapMissed",
                json!({ "jaw_width_m": round4(out.arm.jaw_width_m) }),
            );
        }
        self.track(out.arm);
        if self.open_confirmed {
            return self.lift_off();
        }
        let kp = self.kp_n_per_m.unwrap_or(1.0);
        // Hold the hand where the grip took the cap: a lateral target from a perception estimate would drag the
        // bottle across the table as the arm settles.
        let hold = out.arm.grip_site_m.unwrap_or(out.arm.ee_pos);
        self.press_xyz = [hold[0], hold[1], self.grasp_z - self.preload_n / kp];
        self.go(
            vec![
                mv(
                    self.ee_xyz(self.press_xyz, self.yaw),
                    Some(self.yaw),
                    None,
                    true,
                    limits(None, Some(35)),
                ),
                Primitive::MeasurePayload,
            ],
            Stage::Pressed,
        )
    }

    fn pressed(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        let PrimitiveResult::JointTorques { tau_ext, jacobian } = &out.result else {
            return self.protocol();
        };
        let Some(w) = env_wrench(tau_ext, jacobian) else {
            return Step::fail("NoTorqueSensing", json!({}));
        };
        self.press_measured_n = w[2];
        self.track(out.arm);
        let z = out.arm.ee_pos[2];
        if self.cycles == 0 && self.seg_turned == 0.0 && self.turns == 0.0 {
            self.ee_z_start = z;
        }
        self.ee_z_now = z;
        self.cycle_z0 = z;
        self.cycle_yaw0 = self.yaw;
        self.wrist_blocked = false;
        self.twist_or_regrasp()
    }

    /// The next twist segment within the wrist's limit; at the end of the wrist's travel, judge the cycle.
    fn twist_or_regrasp(&mut self) -> Step {
        let room = self.ccw_room();
        if room <= 1e-3 || self.wrist_blocked {
            return self.end_of_cycle();
        }
        self.seg_start_yaw = self.yaw;
        let delta = room.min(TWIST_SEGMENT_RAD);
        self.seg_target_yaw = self.yaw + delta;
        // Turn with the wrist's last joint alone: the hand rolls about its own axis (the cap's), holding its
        // horizontal position, and floats vertically so the thread can lift it by its pitch.
        self.go(
            vec![Primitive::WristRoll {
                delta_yaw_rad: delta,
                press_n: self.preload_n,
            }],
            Stage::SegmentCap,
        )
    }

    /// After a twist segment: how far the wrist turned, and where the hand is now. The cap's top is hidden
    /// by the hand during a twist, so the rise is read from the hand's height instead of depth.
    fn segment_cap(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        self.track(out.arm);
        self.seg_turned = self.yaw - self.seg_start_yaw;
        self.turns += self.seg_turned.abs() / TAU;
        self.ee_z_now = out.arm.ee_pos[2];
        let commanded = self.seg_target_yaw - self.seg_start_yaw;
        self.wrist_blocked = self.seg_turned < BLOCKED_FRAC * commanded;
        self.go(vec![Primitive::MeasurePayload], Stage::SegmentJudge)
    }

    /// Judge one twist segment: opened, the bottle yielding, or still turning the thread.
    fn judge_segment(&mut self, o: Option<&Outcome>) -> Step {
        let Some(out) = o else {
            return self.protocol();
        };
        let PrimitiveResult::JointTorques { tau_ext, jacobian } = &out.result else {
            return self.protocol();
        };
        let Some(w) = env_wrench(tau_ext, jacobian) else {
            return Step::fail("NoTorqueSensing", json!({}));
        };
        self.ee_z_now = out.arm.ee_pos[2];
        let moment = w[5].abs();
        let press = w[2].max(0.0);
        // Regulate the press to the preload using the measured press force (the commanded depth alone does
        // not set it: the controller's dynamics add force while the hand moves).
        let kp = self.kp_n_per_m.unwrap_or(1.0);
        // The press depth stays within the larger of the feed-forward depth and the cap's radius.
        let Some(c) = self.cap else {
            return self.protocol();
        };
        let deepest = self.grasp_z - (self.preload_n / kp).max(c.radius_m);
        let z = self.press_xyz[2] + PRESS_GAIN * (press - self.preload_n) / kp;
        self.press_xyz[2] = z.clamp(deepest, self.grasp_z);
        self.peak_nm = self.peak_nm.max(moment);
        // A moment drop is not judged here: right after a roll the joint-torque reading carries the handover
        // transient, and a free cap is found by the tug at the end of the cycle either way.

        // Bottle yield: the moment reads the base's capacity at the measured press force, so the bottle spins.
        let Some(cap) = self.cap else {
            return self.protocol();
        };
        let base = base_capacity_nm(self.mu, self.mass_kg, press, cap.body_radius_m);
        if !self.body_held && self.seg_turned.abs() > 1e-3 && moment >= BASE_YIELD_FRAC * base {
            self.spins += 1;
            if self.spins > MAX_SPINS {
                return self.fail_stage(
                    "BottleSpinning",
                    json!({ "moment_nm": round4(moment), "base_nm": round4(base) }),
                );
            }
            // The base yielded at `base`, so the thread torque is at least that: preload for it.
            let bound = moment.max(base);
            self.preload_n = required_preload_n(bound, self.mu, self.mass_kg, cap.body_radius_m)
                .max(self.preload_n);
            self.last_moment_nm = moment;
            return self.regrasp();
        }
        self.last_moment_nm = moment;
        self.twist_or_regrasp()
    }

    /// End of the wrist's travel. The thread should have risen by pitch x turns over the cycle; if the hand
    /// turned but the cap did not rise, the grip slipped on the cap.
    fn end_of_cycle(&mut self) -> Step {
        let turned = self.yaw - self.cycle_yaw0;
        let rise = self.ee_z_now - self.cycle_z0;
        // The pitch is measured once, on the first cycle (before any slip is possible to confuse it), and then kept.
        if self.pitch_m.is_none() && turned.abs() >= TWIST_SEGMENT_RAD && rise > 0.0 {
            self.pitch_m = Some(rise * TAU / turned.abs());
        }
        let stuck = turned.abs() >= TWIST_SEGMENT_RAD
            && match self.pitch_m {
                Some(p) => rise < CYCLE_RISE_FRAC * p * turned.abs() / TAU,
                None => rise <= 0.0,
            };
        // A cycle that turned without rising is either a slip or a cap already off its thread (it spins in
        // place): the tug tells them apart before the slip is counted.
        self.cycle_stuck = stuck.then_some(rise);
        self.tug()
    }

    /// Open test by feel: with the cap still gripped, try to raise the hand by the cap's radius. An engaged
    /// thread holds the cap (it is far stiffer than the arm), so the hand barely moves; a cap off its thread
    /// comes up with the hand.
    fn tug(&mut self) -> Step {
        let Some(c) = self.cap else {
            return self.protocol();
        };
        // Motion targets are grip-point positions: the tug is measured on the grip point too.
        self.tug_z0 = self.grip_z_now;
        let up = [
            self.press_xyz[0],
            self.press_xyz[1],
            self.grip_z_now + c.radius_m,
        ];
        self.go(
            vec![mv(
                self.ee_xyz(up, self.yaw),
                Some(self.yaw),
                None,
                true,
                // The move's default arrival tolerance (about a centimetre) would end the tug early either way.
                MotionLimits {
                    max_steps: Some(TUG_STEPS),
                    tol_m: Some(TUG_TOL_FRAC * c.radius_m),
                    ..Default::default()
                },
            )],
            Stage::Tugged,
        )
    }

    fn tugged(&mut self, o: Option<&Outcome>) -> Step {
        let (Some(out), Some(c)) = (o, self.cap) else {
            return self.protocol();
        };
        self.track(out.arm);
        let risen = self.grip_z_now - self.tug_z0;
        let holds = out.arm.jaw_width_m >= c.radius_m;
        if holds && risen >= TUG_FREE_FRAC * c.radius_m {
            self.open_confirmed = true;
            return self.lift_off();
        }
        if let Some(rise) = self.cycle_stuck.take() {
            self.slips += 1;
            if self.slips > MAX_SLIPS {
                return self.fail_stage(
                    "CapSlipping",
                    json!({ "moment_nm": round4(self.last_moment_nm), "rise_m": round4(rise) }),
                );
            }
        }
        self.regrasp()
    }

    /// The cap is free of the thread: lift it clear of the bottle.
    fn lift_off(&mut self) -> Step {
        let Some(c) = self.cap else {
            return self.protocol();
        };
        let xyz = [c.center[0], c.center[1], self.top + APPROACH_M];
        self.go(
            vec![mv(
                xyz,
                Some(self.yaw),
                None,
                false,
                MotionLimits::default(),
            )],
            Stage::Lifted,
        )
    }

    /// Carry the lifted cap sideways, clear of the bottle, at height.
    fn lifted(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(out) = o {
            self.track(out.arm);
        }
        let Some(c) = self.cap else {
            return self.protocol();
        };
        let [x, y] = Self::left_xy(c);
        self.go(
            vec![mv(
                [x, y, self.top + APPROACH_M],
                Some(self.yaw),
                None,
                false,
                MotionLimits::default(),
            )],
            Stage::Carried,
        )
    }

    /// Lower the cap onto the table beside the bottle. The grasp point cannot pass the table, so it stalls.
    fn carried(&mut self, o: Option<&Outcome>) -> Step {
        let Some((reached, stalled)) = motion(o) else {
            return self.protocol();
        };
        if !reached {
            return motion_fault(stalled);
        }
        let Some(c) = self.cap else {
            return self.protocol();
        };
        let [x, y] = Self::left_xy(c);
        let table_z = self.inp.scene.table_z;
        self.go(
            vec![mv(
                [x, y, table_z],
                Some(self.yaw),
                None,
                true,
                MotionLimits::default(),
            )],
            Stage::Placed,
        )
    }

    fn placed(&mut self) -> Step {
        self.go(vec![grip(false, 10)], Stage::Opened)
    }

    fn opened(&mut self) -> Step {
        let Some(c) = self.cap else {
            return self.protocol();
        };
        let [x, y] = Self::left_xy(c);
        self.go(
            vec![mv(
                [x, y, self.top + APPROACH_M],
                Some(self.yaw),
                None,
                false,
                MotionLimits::default(),
            )],
            Stage::Retreated,
        )
    }

    fn retreated(&mut self) -> Step {
        let scene = self.inp.scene.clone();
        self.go(
            vec![home(&scene, false), Primitive::RecordFrame],
            Stage::Finished,
        )
    }

    fn finished(&self) -> Step {
        Step::Done {
            report: json!({
                "ok": true,
                "cycles": self.cycles,
                "turns": round4(self.turns),
                "preload_n": round4(self.preload_n),
                "press_measured_n": round4(self.press_measured_n),
                "pitch_m": self.pitch_m.map(round4),
                "cap_rise_m": round4(self.ee_z_now - self.ee_z_start),
                "cap_top_rise_m": round4(self.ee_z_now - self.ee_z_start),
                "spins": self.spins,
                "slips": self.slips,
            }),
        }
    }

    fn resume(&mut self, stage: Stage, o: Option<&Outcome>) -> Step {
        self.stage = stage;
        match stage {
            Stage::Start => self.start(),
            Stage::Perceived => self.perceived(o),
            Stage::Approached => self.approached(o),
            Stage::Descended => self.descended(o),
            Stage::Reperceived => self.reperceive(o),
            Stage::Recentred => self.recentred(o),
            Stage::Unwinding => self.unwinding(o),
            Stage::Regripping => self.regripping(),
            Stage::Gripped => self.gripped(o),
            Stage::Pressed => self.pressed(o),
            Stage::SegmentCap => self.segment_cap(o),
            Stage::SegmentJudge => self.judge_segment(o),
            Stage::Tugged => self.tugged(o),
            Stage::Lifted => self.lifted(o),
            Stage::Carried => self.carried(o),
            Stage::Placed => self.placed(),
            Stage::Opened => self.opened(),
            Stage::Retreated => self.retreated(),
            Stage::Finished => self.finished(),
        }
    }
}

fn motion(o: Option<&Outcome>) -> Option<(bool, bool)> {
    match o.map(|o| &o.result) {
        Some(PrimitiveResult::Motion { reached, stalled }) => Some((*reached, *stalled)),
        _ => None,
    }
}

impl SkillProgram for Unscrew {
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
    use serde_json::json;

    const BODY_R: f64 = 0.032;
    const CAP_R: f64 = 0.020;
    const PITCH: f64 = 0.004;
    const THREAD_L: f64 = 0.012;
    const KP: f64 = 150.0;

    /// Physical stand-in for the sim: a bottle whose cap is held by a thread of torque `thread_nm`.
    struct Rig {
        yaw: f64,
        grasp_z: f64,
        z: f64,
        grip_closed: bool,
        top: f64,
        top0: f64,
        engaged: bool,
        thread_nm: f64,
        grip_capacity_nm: f64,
        mass_kg: f64,
        torque_reading: f64,
        press_n: f64,
        /// How far the hand rose above the cap's grasp height when tugged (half the tug on the thread).
        hand_lift: f64,
        lo: f64,
        hi: f64,
        log: Vec<Primitive>,
    }

    impl Rig {
        fn new(thread_nm: f64, grip_capacity_nm: f64) -> Self {
            Self {
                yaw: 0.0,
                grasp_z: 0.0,
                z: 1.1,
                grip_closed: false,
                top: 0.24,
                top0: 0.24,
                engaged: true,
                thread_nm,
                grip_capacity_nm,
                mass_kg: BOTTLE_MASS_ASSUMED_KG,
                torque_reading: 0.0,
                press_n: 0.0,
                hand_lift: 0.0,
                lo: -2.9,
                hi: 2.9,
                log: Vec::new(),
            }
        }

        fn base(&self) -> f64 {
            base_capacity_nm(TABLE_MU_ASSUMED, self.mass_kg, self.press_n, BODY_R)
        }

        fn respond(&mut self, p: &Primitive) -> PrimitiveResult {
            self.log.push(p.clone());
            match p {
                Primitive::MeasureCap { .. } => PrimitiveResult::Cap {
                    top_z: Some(self.top),
                    center: Some([0.1, 0.0]),
                    radius_m: Some(CAP_R),
                    body_radius_m: Some(BODY_R),
                },
                Primitive::Grip { closed, .. } => {
                    self.grip_closed = *closed;
                    if *closed {
                        self.grasp_z = self.z;
                    }
                    PrimitiveResult::Done
                }
                Primitive::WristRoll {
                    delta_yaw_rad,
                    press_n,
                } => {
                    let next_yaw = self.yaw + delta_yaw_rad;
                    let reached = (self.lo..=self.hi).contains(&next_yaw);
                    let clamped_yaw = next_yaw.clamp(self.lo, self.hi);
                    if self.grip_closed {
                        self.press_n = *press_n;
                        self.apply_twist(clamped_yaw - self.yaw);
                    }
                    self.yaw = clamped_yaw;
                    PrimitiveResult::Motion {
                        reached,
                        stalled: !reached,
                    }
                }
                Primitive::MoveTo { xyz, wrist, .. } => {
                    let target_yaw = wrist.yaw_rad.unwrap_or(self.yaw);
                    let yaw_ok = (self.lo..=self.hi).contains(&target_yaw);
                    let clamped_yaw = target_yaw.clamp(self.lo, self.hi);
                    if self.grip_closed {
                        self.apply_twist(clamped_yaw - self.yaw);
                    }
                    self.yaw = clamped_yaw;
                    self.press_n = if self.grip_closed {
                        ((self.grasp_z - xyz[2]).max(0.0)) * KP
                    } else {
                        0.0
                    };
                    // A tug on the held cap: on the thread the bottle and its holder stretch in series with
                    // the hand, which rises half the tug; a free cap follows the hand all the way.
                    let up = xyz[2] - (self.grasp_z + self.top - self.top0);
                    self.hand_lift = match (self.grip_closed && up > 0.0, self.engaged) {
                        (false, _) => 0.0,
                        (true, true) => 0.5 * up,
                        (true, false) => up,
                    };
                    self.z = xyz[2];
                    PrimitiveResult::Motion {
                        reached: yaw_ok,
                        stalled: !yaw_ok,
                    }
                }
                Primitive::MeasurePayload => {
                    let mut tau = vec![0.0; 7];
                    tau[2] = self.press_n;
                    tau[5] = -self.torque_reading;
                    let mut jac = vec![0.0; 42];
                    for r in 0..6 {
                        jac[r * 7 + r] = 1.0;
                    }
                    PrimitiveResult::JointTorques {
                        tau_ext: tau,
                        jacobian: jac,
                    }
                }
                _ => PrimitiveResult::Done,
            }
        }

        /// Turn the wrist by `d` with the cap gripped: the thread rises, or the bottle or grip yields.
        fn apply_twist(&mut self, d: f64) {
            if !self.engaged {
                self.torque_reading = 0.0;
                return;
            }
            let base = self.base();
            let thread = self.thread_nm;
            if thread <= base.min(self.grip_capacity_nm) {
                self.top += PITCH * d / TAU;
                self.torque_reading = thread;
                if self.top - self.top0 >= THREAD_L {
                    self.engaged = false;
                }
            } else if base <= self.grip_capacity_nm {
                self.torque_reading = base; // the bottle yields at its base; the cap stays put
            } else {
                self.torque_reading = self.grip_capacity_nm; // the grip yields; cap and bottle hold
            }
        }
    }

    fn input(travel_rad: f64) -> ContactInput {
        serde_json::from_value(json!({
            "point": [0.1, 0.0, 0.9],
            "object": { "pos_world": [0.1, 0.0, 0.9], "half_extents": [BODY_R, BODY_R, 0.12],
                        "handle_grasp": null, "curved_spine": null, "deformable_ridge": null },
            "scene": {
                "table_z": 0.8, "gripper_max_width_m": 0.08, "home_yaw": 0.0,
                "ee_pos": [0.0, 0.0, 1.1], "ee_yaw": 0.0, "camera_xyz": null,
                "clusters": [], "wrist_servo_default": false, "held_object": null,
                "home_ee": [-0.1, 0.0, 1.1]
            },
            "args": {
                "wrist_ccw_travel_rad": travel_rad,
                "press_stiffness_n_per_m": KP,
            },
        }))
        .unwrap()
    }

    /// Run the program against the rig until it stops; returns the final step and the number of primitives.
    fn drive(rig: &mut Rig, travel_rad: f64) -> (Step, usize) {
        let mut prog = Unscrew::new(input(travel_rad));
        let mut step = prog.next(None);
        let mut n = 0;
        for _ in 0..4000 {
            let primitive = match &step {
                Step::Do { primitive } => primitive.clone(),
                _ => break,
            };
            let result = rig.respond(&primitive);
            // The hand rides on the cap: its height rises with the cap's rise on the thread.
            let arm = ArmReading {
                ee_pos: [0.0, 0.0, rig.grasp_z + (rig.top - rig.top0) + rig.hand_lift],
                ee_yaw: rig.yaw,
                jaw_width_m: if rig.grip_closed { 2.0 * CAP_R } else { 0.08 },
                slip: false,
                grip_site_m: None,
            };
            n += 1;
            step = prog.next(Some(&Outcome { arm, result }));
        }
        (step, n)
    }

    #[test]
    fn base_holds_the_thread_only_with_enough_preload() {
        let base0 = base_capacity_nm(1.0, 0.5, 0.0, BODY_R);
        assert!((base0 - 0.5 * G_M_S2 * disc_radius_m(BODY_R)).abs() < 1e-12);
        let need = required_preload_n(0.3, 1.0, 0.5, BODY_R);
        assert!(base_capacity_nm(1.0, 0.5, need, BODY_R) >= 0.3 * PRELOAD_SAFETY - 1e-9);
        assert_eq!(required_preload_n(0.0, 1.0, 0.5, BODY_R), 0.0);
    }

    #[test]
    fn env_wrench_reads_the_moment_about_the_vertical() {
        let mut tau = vec![0.0; 7];
        tau[2] = 4.0;
        tau[5] = -0.25;
        let mut jac = vec![0.0; 42];
        for r in 0..6 {
            jac[r * 7 + r] = 1.0;
        }
        let w = env_wrench(&tau, &jac).unwrap();
        assert!((w[2] - 4.0).abs() < 1e-9 && (w[5] + 0.25).abs() < 1e-9);
    }

    #[test]
    fn ratchet_cycles_then_lifts_once_the_thread_runs_out() {
        let mut rig = Rig::new(0.1, 1.0);
        rig.press_n = 0.0;
        let (step, _) = drive(&mut rig, 5.0);
        let Step::Done { report } = step else {
            panic!("expected done, got {step:?}");
        };
        assert_eq!(report["ok"], json!(true));
        assert!(report["cycles"].as_u64().unwrap() >= 1, "{report}");
        assert!(
            report["cap_top_rise_m"].as_f64().unwrap() >= THREAD_L - 1e-9,
            "{report}"
        );
        // Wrist unwinds: several release (open) primitives and a return in segments shorter than the twist.
        let opens = rig
            .log
            .iter()
            .filter(|p| matches!(p, Primitive::Grip { closed: false, .. }))
            .count();
        assert!(
            opens >= 2,
            "expected at least one regrasp, got {opens} releases"
        );
    }

    #[test]
    fn bottle_spinning_raises_the_preload_and_eventually_holds() {
        // A thread stronger than the unloaded base: the first twist spins the bottle.
        let mut rig = Rig::new(0.3, 1.0);
        let (step, _) = drive(&mut rig, 5.0);
        let Step::Done { report } = step else {
            panic!("expected done, got {step:?}");
        };
        assert!(report["spins"].as_u64().unwrap() >= 1, "{report}");
        assert!(report["preload_n"].as_f64().unwrap() > 0.0, "{report}");
        let need = required_preload_n(0.3, TABLE_MU_ASSUMED, BOTTLE_MASS_ASSUMED_KG, BODY_R);
        assert!(
            report["preload_n"].as_f64().unwrap() <= 1.2 * (need + BOTTLE_MASS_ASSUMED_KG * G_M_S2),
            "{report}"
        );
    }

    #[test]
    fn cap_slipping_regrasps_and_then_faults() {
        // The grip gives out below the base's capacity: the cap turns in the hand, not on the thread.
        let mut rig = Rig::new(0.3, 0.05);
        let (step, _) = drive(&mut rig, 5.0);
        match step {
            Step::Fail { fault, .. } => assert_eq!(fault["kind"], json!("CapSlipping"), "{fault}"),
            other => panic!("expected CapSlipping, got {other:?}"),
        }
        let opens = rig
            .log
            .iter()
            .filter(|p| matches!(p, Primitive::Grip { closed: false, .. }))
            .count();
        assert!(opens >= MAX_SLIPS as usize, "{opens}");
    }

    #[test]
    fn missing_wrist_limits_is_rejected() {
        let mut inp = input(5.0);
        inp.args = json!({ "press_stiffness_n_per_m": KP });
        let mut prog = Unscrew::new(inp);
        assert!(matches!(prog.next(None), Step::Fail { .. }));
    }
}
