//! What closing the hand tells about a thing.
//!
//! Two flat pads that close on a body turn it until its sides lie flat against them and bring it to the middle.
//! So once it is held, its turn and its place between the pads are known better than any camera saw them.

use crate::backend::RobotBackend;
use crate::fabric::GeometricFabricController;
use crate::skills::SkillContext;
use crate::skills::executor::valid_feedback;
use crate::skills::touching::PUSH_N;
use fulcrum_memory::WorldMemory;
use fulcrum_types::{ControllerMode, FaultKind, ObjectKey, ObjectSlot, SafetyFault};
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use std::f64::consts::FRAC_PI_2;

/// Seen turned against the pads by more than this, it is not held by its flat sides (rad), unless the pads stand
/// just as far apart as those sides are.
const MOST_TURN_RAD: f64 = 0.45;
/// The pads measure a side to within this (m). Held by its corners a square stands them wider apart than that.
const SIDE_M: f64 = 0.004;

/// How fast the jaws move (m/s). Light fingers that move fast still hit hard: at full speed 60 N on a wall.
const JAW_M_S: f64 = 0.25;
/// Longest wait for the jaws to come to rest on a thing (ms).
const MOST_TICKS: usize = 900;
const LEAST_TICKS: usize = 45;

impl SkillContext<'_> {
    /// Move the jaws to `width_m`, or until they hold something. The arm still moves a little when it arrives, and
    /// is held firmly at `stand`: with a soft hold the hand sank by a centimetre while it closed.
    ///
    /// Only sideways it gives way. A thing never stands exactly in the middle, so one finger meets it first, and the
    /// hand moves over to it instead of pushing it along. For the same reason a finger that meets something firm,
    /// closing or opening, is not driven into it.
    pub fn move_jaws(
        &mut self,
        backend: &mut dyn RobotBackend,
        width_m: f64,
        stand: Stand,
        contact: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        let dt = self.cfg.robot.control_dt_s;
        let here = backend.forward_kinematics(&backend.state().q);
        // The hand follows a moving target this much later.
        let lag_s = self.cfg.motion.fabric_kd_pos / self.cfg.motion.fabric_kp_pos;
        let across: Vector3<f64> = here.ee_rot.column(1).into();
        let from_m = backend.state().jaw_width_m;
        let mut rest = JawRest::at(from_m);
        let mut aside = GiveWay::within(0.5 * (from_m - width_m).abs());
        self.observer.reset();
        for tick in 1..=MOST_TICKS {
            if self.shm.is_some_and(|b| b.is_cancelled(self.cmd_id)) {
                let fault = SafetyFault::simple(FaultKind::Cancelled);
                self.enter_safe_hold(backend, fault);
                return Err(fault);
            }
            let (st, fk, m, h) = backend.live_kin_and_dyn();
            if !valid_feedback(&st, self.cfg.robot.dof) {
                return Err(SafetyFault::simple(FaultKind::EmergencyStop));
            }
            self.observer.prime(&m, &st.qdot);
            let tau = GeometricFabricController::compute_torque(
                &self.cfg.robot,
                &self.cfg.motion,
                &fk,
                &m,
                &h,
                &st.q,
                &st.qdot,
                stand.at + stand.pace() * (dt * tick as f64 + lag_s) + across * aside.moved_m,
                here.ee_rot,
                None,
                self.mem,
                contact,
            );
            let way_m = JAW_M_S * dt * tick as f64;
            let target_m = from_m + (width_m - from_m).clamp(-way_m, way_m);
            self.drive(backend, &tau, &st.qdot, target_m);
            let after = backend.state();
            let push = self
                .observer
                .update(&m, &h, &fk.jac_p, &after.qdot, &tau, dt);
            self.peak_force_n = self.peak_force_n.max(push.norm() as f32);
            aside.follow(push.dot(&across), dt)?;
            let at_rest = rest.reached(after.jaw_width_m);
            if tick >= LEAST_TICKS && way_m >= (width_m - from_m).abs() && at_rest {
                break;
            }
        }
        Ok(())
    }

    /// Open the hand after a grip that failed. A finger may stand between things then, so it opens as gently as it
    /// closed. When something is in the way the jaws stay as wide as they got.
    pub fn let_go(&mut self, backend: &mut dyn RobotBackend, width_m: f64, contact: &[ObjectKey]) {
        let stand = Stand::here(backend);
        if let Err(fault) = self.move_jaws(backend, width_m, stand, contact) {
            self.publish_telemetry(backend, ControllerMode::Executing, Vector3::zeros(), fault);
        }
    }
}

/// Where the hand stands while its jaws move. A thing on a belt moves on meanwhile, and the hand goes with it.
#[derive(Clone, Copy, Debug)]
pub struct Stand {
    pub at: Vector3<f64>,
    /// How fast the place moves (m/s).
    pub speed: Vector3<f64>,
}

impl Stand {
    pub fn here(backend: &dyn RobotBackend) -> Self {
        Self {
            at: backend.forward_kinematics(&backend.state().q).ee_pos,
            speed: Vector3::zeros(),
        }
    }

    /// How fast the hand goes along while its jaws move. It feels its way then and avoids nothing, so a thing at rest is
    /// not followed at all, and no wrong speed carries the hand far.
    fn pace(&self) -> Vector3<f64> {
        if !is_moving(&self.speed) {
            return Vector3::zeros();
        }
        self.speed * (MOST_SPEED_M_S / self.speed.norm()).min(1.0)
    }

    /// This far from the middle of a thing, where that is now. The picture that showed it is `age_s` old.
    pub fn beside(thing: &ObjectSlot, off: Vector3<f64>, age_s: f64) -> Self {
        let speed = Vector3::from(thing.vel_world.map(f64::from));
        Self {
            at: Vector3::from(thing.pos_world.map(f64::from)) + off + speed * age_s,
            speed,
        }
    }
}

/// Slower than this is not told from standing still (m/s).
const LEAST_SPEED_M_S: f64 = 0.004;
/// Nothing faster than this is gone along with while the jaws move (m/s).
const MOST_SPEED_M_S: f64 = 0.06;

pub(super) fn is_moving(speed: &Vector3<f64>) -> bool {
    speed.norm() > LEAST_SPEED_M_S
}

/// How long ago the newest picture was taken (s).
pub(super) fn picture_age_s(mem: &WorldMemory, now_ns: u64) -> f64 {
    now_ns.saturating_sub(mem.last_tick_ns) as f64 * 1e-9
}

/// How the hand gives way sideways while its jaws move.
struct GiveWay {
    moved_m: f64,
    most_m: f64,
}

impl GiveWay {
    /// Further than `most_m` the thing would have stood beside the fingers and not between them.
    fn within(most_m: f64) -> Self {
        Self {
            moved_m: 0.0,
            most_m,
        }
    }

    /// Pushed with `PUSH_N`, the hand moves aside as fast as the finger comes on, which then stands still.
    fn follow(&mut self, push_n: f64, dt: f64) -> Result<(), SafetyFault> {
        self.moved_m += push_n / PUSH_N * 0.5 * JAW_M_S * dt;
        if self.moved_m.abs() <= self.most_m {
            return Ok(());
        }
        let mut fault = SafetyFault::simple(FaultKind::ForceLimitExceeded);
        fault.metric_a = push_n.abs() as f32;
        fault.metric_b = PUSH_N as f32;
        Err(fault)
    }
}

/// The thing where it is by now, if it moves. It was `seen` before the hand went down to it, and `last` in a picture that
/// is `age_s` old. A thing at rest is left as it was seen, before the hand hid it.
pub(super) fn moved_on(seen: &ObjectSlot, last: &ObjectSlot, age_s: f64) -> ObjectSlot {
    if !is_moving(&Vector3::from(last.vel_world.map(f64::from))) {
        return *seen;
    }
    let now = Stand::beside(last, Vector3::zeros(), age_s).at;
    ObjectSlot {
        pos_world: [now.x as f32, now.y as f32, seen.pos_world[2]],
        ..*seen
    }
}

/// Turn of the hand about the vertical (rad).
pub fn hand_yaw(rot: &Matrix3<f64>) -> f64 {
    rot[(1, 0)].atan2(rot[(0, 0)])
}

/// The held thing as the pads have it. `beside` is how far beside its middle the hand meant to grip it, `jaw_m` how
/// far apart the pads stand. A round thing always lies flat, whatever turn the cameras believed it had.
pub fn as_held(
    seen: &ObjectSlot,
    hand: Vector3<f64>,
    hand_rot: Matrix3<f64>,
    beside: Vector3<f64>,
    jaw_m: f64,
) -> ObjectSlot {
    let closing: Vector3<f64> = hand_rot.column(1).into();
    let [w, x, y, z] = seen.quat_world.map(f64::from);
    let turn = UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z));
    let side = turn * Vector3::x();
    let off = closing.y.atan2(closing.x) - side.y.atan2(side.x);
    let quarters = (off / FRAC_PI_2).round();
    let off = off - quarters * FRAC_PI_2;
    let across = seen.half_extents[quarters.rem_euclid(2.0) as usize];
    let flat = (jaw_m - 2.0 * f64::from(across)).abs() < SIDE_M;
    if (off.abs() > MOST_TURN_RAD && !flat) || closing.z.abs() > 0.3 {
        return *seen;
    }
    let turned = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), off) * turn;
    let middle = Vector3::from(seen.pos_world.map(f64::from));
    let wrong = (middle - (hand - beside)).dot(&closing);
    let middle = middle - closing * wrong;
    ObjectSlot {
        pos_world: [middle.x, middle.y, middle.z].map(|v| v as f32),
        quat_world: [turned.w, turned.i, turned.j, turned.k].map(|v| v as f32),
        ..*seen
    }
}

/// Tells when closing or opening jaws have stopped. A thing that turns between the pads until its sides lie flat
/// lets them creep on for a while; only then does their width mean anything.
pub(super) struct JawRest {
    since_m: f64,
    ticks: usize,
}

impl JawRest {
    const TICKS: usize = 20;
    /// Most movement in all these ticks together (m).
    const STILL_M: f64 = 2e-4;

    pub fn at(width_m: f64) -> Self {
        Self {
            since_m: width_m,
            ticks: 0,
        }
    }

    /// Take in the width one tick later. Returns whether the jaws are at rest.
    pub fn reached(&mut self, width_m: f64) -> bool {
        if (width_m - self.since_m).abs() <= Self::STILL_M {
            self.ticks += 1;
        } else {
            *self = Self::at(width_m);
        }
        self.ticks >= Self::TICKS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_speed_does_not_carry_the_closing_hand_away() {
        let at = |x| Stand {
            at: Vector3::zeros(),
            speed: Vector3::new(x, 0.0, 0.0),
        };
        assert_eq!(at(0.002).pace(), Vector3::zeros());
        assert_eq!(at(0.022).pace().x, 0.022);
        assert!((at(-1.0).pace().x + MOST_SPEED_M_S).abs() < 1e-12);
    }
    use crate::skills::rotate_around_axis;

    fn slot(x: f32, y: f32, yaw: f32) -> ObjectSlot {
        ObjectSlot {
            pos_world: [x, y, 0.03],
            quat_world: [(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()],
            half_extents: [0.03, 0.015, 0.03],
            ..Default::default()
        }
    }

    #[test]
    fn the_hand_goes_where_a_moving_thing_is_by_now() {
        let can = ObjectSlot {
            vel_world: [0.0, -0.020, 0.0],
            ..slot(0.5, 0.1, 0.0)
        };
        let up = Vector3::new(0.0, 0.0, 0.05);
        let stand = Stand::beside(&can, up, 0.1);
        assert!((stand.at - Vector3::new(0.5, 0.098, 0.08)).norm() < 1e-6);
        assert!(is_moving(&stand.speed));
        assert!(!is_moving(&Vector3::new(0.002, 0.0, 0.0)), "noise");
    }

    #[test]
    fn a_thing_from_a_belt_is_held_where_it_was_when_the_hand_closed() {
        let seen = slot(0.5, 0.10, 0.3);
        let rides = ObjectSlot {
            vel_world: [0.0, -0.02, 0.0],
            ..slot(0.5, 0.08, 0.0)
        };
        let held = moved_on(&seen, &rides, 0.5);
        assert!((held.pos_world[1] - 0.07).abs() < 1e-6);
        assert_eq!(held.quat_world, seen.quat_world, "its turn as seen before");
        let lies = moved_on(&seen, &slot(0.5, 0.08, 0.0), 0.5);
        assert_eq!(lies.pos_world, seen.pos_world);
    }

    fn yaw(s: &ObjectSlot) -> f32 {
        2.0 * s.quat_world[3].atan2(s.quat_world[0])
    }

    fn hand(yaw: f64) -> Matrix3<f64> {
        rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw)
    }

    #[test]
    fn the_thing_lies_flat_between_the_pads() {
        // Seen 8 degrees askew and 5 mm off, along and across the pads.
        let at = Vector3::new(0.5, 0.1, 0.04);
        let s = as_held(
            &slot(0.505, 0.105, 0.14),
            at,
            hand(0.0),
            Vector3::zeros(),
            0.03,
        );
        assert!(yaw(&s).abs() < 1e-5);
        assert!(
            (s.pos_world[1] - 0.1).abs() < 1e-5,
            "centred across the pads"
        );
        assert!((s.pos_world[0] - 0.505).abs() < 1e-5, "free along them");
    }

    #[test]
    fn a_grip_beside_the_middle_stays_beside_it() {
        let at = Vector3::new(0.5, 0.1, 0.04);
        let beside = Vector3::new(0.0, 0.01, 0.0);
        let s = as_held(&slot(0.5, 0.093, 0.0), at, hand(0.0), beside, 0.03);
        assert!((s.pos_world[1] - 0.09).abs() < 1e-5);
    }

    #[test]
    fn a_corner_grip_is_left_as_seen() {
        let seen = slot(0.5, 0.1, 0.7);
        let s = as_held(
            &seen,
            Vector3::new(0.5, 0.1, 0.04),
            hand(0.0),
            Vector3::zeros(),
            0.055,
        );
        assert_eq!(s.quat_world, seen.quat_world);
    }

    #[test]
    fn a_round_thing_lies_flat_whatever_turn_was_believed() {
        let can = ObjectSlot {
            half_extents: [0.021, 0.021, 0.032],
            ..slot(0.5, 0.1, 0.7)
        };
        let at = Vector3::new(0.5, 0.1, 0.04);
        let s = as_held(&can, at, hand(0.0), Vector3::zeros(), 0.042);
        let turn = yaw(&s).rem_euclid(FRAC_PI_2 as f32);
        assert!(turn.min(FRAC_PI_2 as f32 - turn) < 1e-4, "{turn}");
    }

    /// A plug stood askew: the pads met it at 35 mm and crept to 28 mm while it turned.
    #[test]
    fn jaws_that_creep_are_not_at_rest() {
        let mut rest = JawRest::at(0.035);
        assert!((1..200).all(|t| !rest.reached(0.035 - 3.6e-5 * f64::from(t))));
        let still = (0..JawRest::TICKS + 1).any(|_| rest.reached(0.028));
        assert!(still);
    }
}
