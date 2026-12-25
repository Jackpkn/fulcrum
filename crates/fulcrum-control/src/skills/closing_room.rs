//! Whether the fingers can close: the space each pad sweeps from the open hand to the sides of the thing.
//!
//! The way down is checked with open fingers. A finger that comes down behind the wall of a box passes that check,
//! and then closes on the wall with the whole grip.
//!
//! Only what was measured counts here. Between things that stand close there is always some space no camera sees; what
//! may hide there is met slowly and with little force (`move_jaws`).

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::grasp_choice::PAD_HALF_WIDTH_M;
use crate::swept::ObstacleSet;
use fulcrum_memory::{SparseEsdf, rotate_vec_by_quat};
use fulcrum_types::{FaultKind, ObjectSlot, RobotSpec, SafetyFault};
use nalgebra::{Matrix3, Vector3};

/// Fault code: a finger would close on something else than the thing.
const CLOSES_ON_SOMETHING: u32 = 31;
/// However long ago a thing was seen, its points count from no farther than this (m).
const MOST_DOUBT_M: f32 = 0.02;

/// The space both pads sweep, in the frame of the hand: x along the pads, y the way they close, z out of the hand.
#[derive(Clone, Copy, Debug)]
struct Sweep {
    at: Vector3<f64>,
    rot: Matrix3<f64>,
    /// Distance of a pad from the middle, closed on the thing and open.
    across: [f64; 2],
    /// Height of the pads.
    along: [f64; 2],
}

impl Sweep {
    /// `blur_m` is how far a point may be from the surface it stands for. It is taken off at both ends, since that
    /// close to a side a point may belong to the thing, or stand behind the open pad, where the way down is checked.
    fn new(
        robot: &RobotSpec,
        at: Vector3<f64>,
        rot: Matrix3<f64>,
        half_width_m: f64,
        blur_m: f64,
    ) -> Self {
        let tip = robot.gripper_tip_overhang_m;
        Self {
            at,
            rot,
            across: [
                half_width_m + blur_m,
                0.5 * robot.gripper_max_width_m - blur_m,
            ],
            along: [tip - robot.gripper_finger_length_m, tip],
        }
    }

    fn is_empty(&self) -> bool {
        self.across[0] >= self.across[1]
    }

    /// Distance (m) of a point to this space, 0 inside.
    fn distance(&self, p: [f32; 3]) -> f64 {
        let p = self.rot.transpose() * (Vector3::from(p.map(f64::from)) - self.at);
        let beyond = |v: f64, [lo, hi]: [f64; 2]| (lo - v).max(v - hi).max(0.0);
        Vector3::new(
            beyond(p.x.abs(), [0.0, PAD_HALF_WIDTH_M]),
            beyond(p.y.abs(), self.across),
            beyond(p.z, self.along),
        )
        .norm()
    }

    /// Room (m) left to the nearest of these points, each with the doubt (m) about where it is, when the camera's
    /// error is taken off.
    fn room(&self, points: impl Iterator<Item = ([f32; 3], f32)>, blur_m: f32) -> f32 {
        if self.is_empty() {
            return f32::MAX;
        }
        points
            .map(|(p, doubt_m)| self.distance(p) as f32 - doubt_m - blur_m)
            .fold(f32::MAX, f32::min)
    }
}

/// How far the sides of a thing are from its middle along the way the fingers close. Exact for round things and for
/// flat sides that face the pads.
pub(crate) fn half_width(slot: &ObjectSlot, rot: &Matrix3<f64>) -> f64 {
    let closing: Vector3<f64> = rot.column(1).into();
    let share = |k: usize| {
        let mut axis = [0.0; 3];
        axis[k] = 1.0;
        let axis = rotate_vec_by_quat(slot.quat_world, axis).map(f64::from);
        closing.dot(&Vector3::from(axis)) * f64::from(slot.half_extents[k])
    };
    Vector3::new(share(0), share(1), share(2)).norm()
}

impl SkillContext<'_> {
    /// Room (m) for closing the hand here on `thing`, held where it has this half width. Below 0 a finger may meet
    /// something else first.
    pub(crate) fn closing_room(
        &self,
        (at, rot): (Vector3<f64>, Matrix3<f64>),
        (thing, half_width_m): (&ObjectSlot, f64),
    ) -> f32 {
        let blur_m = self.mem.esdf.quantization_error_m();
        let sweep = Sweep::new(&self.cfg.robot, at, rot, half_width_m, f64::from(blur_m));
        let slots = self.mem.objects.active_slots();
        let (now_ns, spatial) = (self.mem.last_tick_ns, &self.mem.cfg);
        let doubt_m = |key| {
            let slot = slots.iter().find(|s| s.key == key);
            slot.map_or(0.0, |s| {
                SparseEsdf::object_uncertainty_margin_m(s, now_ns, spatial)
            })
        };
        let apart = self.mem.esdf.apart_from(thing, slots);
        let near = blur_m + MOST_DOUBT_M;
        let points = apart
            .into_iter()
            .filter(|(p, _)| sweep.distance(*p) as f32 <= near)
            .map(|(p, owner)| (p, doubt_m(owner).min(MOST_DOUBT_M)));
        sweep.room(points, blur_m)
    }

    /// The last look before the hand goes down to a grasp.
    pub(crate) fn require_closing_room(
        &self,
        place: (Vector3<f64>, Matrix3<f64>),
        held: (&ObjectSlot, f64),
    ) -> Result<(), SafetyFault> {
        let key = held.0.key;
        let room = self.closing_room(place, held);
        if room >= 0.0 {
            return Ok(());
        }
        let mut fault = SafetyFault::simple(FaultKind::SweptCollision);
        fault.subject = key;
        fault.link_or_code = CLOSES_ON_SOMETHING;
        fault.metric_a = room;
        Err(fault)
    }

    /// Room (m) for the open hand at a grasp, or how much it lacks for closing there.
    pub(crate) fn grasp_room_among(
        &mut self,
        backend: &dyn RobotBackend,
        (at, rot): (Vector3<f64>, Matrix3<f64>),
        held: (&ObjectSlot, f64),
        obs: &ObstacleSet,
    ) -> f32 {
        let closing = self.closing_room((at, rot), held);
        if closing < 0.0 {
            return closing;
        }
        self.margin_among(backend, at, rot, obs)
    }

    pub(crate) fn grasp_room(
        &mut self,
        backend: &dyn RobotBackend,
        place: (Vector3<f64>, Matrix3<f64>),
        held: (&ObjectSlot, f64),
    ) -> f32 {
        let obs = ObstacleSet::from_memory(self.mem, self.scope(&[held.0.key]), self.held);
        self.grasp_room_among(backend, place, held, &obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLUR_M: f64 = 0.0035;

    /// The hand at the origin, pointing down, closing along y on a thing 20 mm wide.
    fn sweep() -> Sweep {
        let rot = SkillContext::top_down_rot();
        Sweep {
            at: Vector3::zeros(),
            rot,
            across: [0.010 + BLUR_M, 0.040 - BLUR_M],
            along: [-0.030, 0.020],
        }
    }

    fn room_with(p: [f32; 3]) -> f32 {
        sweep().room([(p, 0.0)].into_iter(), BLUR_M as f32)
    }

    #[test]
    fn a_wall_between_a_finger_and_the_thing_leaves_no_room() {
        assert!(room_with([0.0, 0.025, 0.0]) < 0.0);
        assert!(room_with([0.0, -0.025, 0.0]) < 0.0, "on either side");
    }

    /// The finger that pressed a bin with 60 N had its tip 0.3 mm below the top of the wall.
    #[test]
    fn a_wall_that_ends_just_below_the_tips_may_reach_higher_than_it_was_seen() {
        assert!(room_with([0.0, 0.025, -0.021]) < 0.0);
        assert!(room_with([0.0, 0.025, -0.030]) > 0.0);
    }

    #[test]
    fn what_stands_behind_the_open_finger_or_beside_the_pads_is_not_in_the_way() {
        assert!(room_with([0.0, 0.041, 0.0]) > 0.0);
        assert!(room_with([0.020, 0.025, 0.0]) > 0.0);
    }

    #[test]
    fn a_thing_that_may_have_moved_needs_more_room() {
        let near = [0.020, 0.025, 0.0];
        assert!(room_with(near) > 0.0);
        assert!(sweep().room([(near, 0.01)].into_iter(), BLUR_M as f32) < 0.0);
    }

    #[test]
    fn the_sides_of_the_thing_itself_do_not_count() {
        assert!(room_with([0.0, 0.0095, 0.0]) > 0.0);
    }

    #[test]
    fn a_thing_as_wide_as_the_hand_leaves_nothing_to_sweep() {
        let mut s = sweep();
        s.across[0] = 0.041;
        let beside = ([0.0, 0.0405, 0.0], 0.0);
        assert_eq!(s.room([beside].into_iter(), 0.0), f32::MAX);
    }

    #[test]
    fn the_width_is_the_one_between_the_pads() {
        let quarter = std::f32::consts::FRAC_PI_4;
        let slot = ObjectSlot {
            half_extents: [0.03, 0.01, 0.02],
            quat_world: [quarter.cos(), 0.0, 0.0, quarter.sin()],
            ..Default::default()
        };
        // Turned by a quarter, the long side lies along y.
        let w = half_width(&slot, &SkillContext::top_down_rot());
        assert!((w - 0.03).abs() < 1e-6, "{w}");
    }
}
