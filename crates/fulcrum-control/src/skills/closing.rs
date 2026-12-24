//! What closing the hand tells about a thing.
//!
//! Two flat pads that close on a body turn it until its sides lie flat against them and bring it to the middle.
//! So once it is held, its turn and its place between the pads are known better than any camera saw them.

use fulcrum_types::ObjectSlot;
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use std::f64::consts::FRAC_PI_2;

/// Seen turned against the pads by more than this, it is not held by its flat sides (rad), unless the pads stand
/// just as far apart as those sides are.
const MOST_TURN_RAD: f64 = 0.45;
/// The pads measure a side to within this (m). Held by its corners a square stands them wider apart than that.
const SIDE_M: f64 = 0.004;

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
    use crate::skills::{SkillContext, rotate_around_axis};

    fn slot(x: f32, y: f32, yaw: f32) -> ObjectSlot {
        ObjectSlot {
            pos_world: [x, y, 0.03],
            quat_world: [(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()],
            half_extents: [0.03, 0.015, 0.03],
            ..Default::default()
        }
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
