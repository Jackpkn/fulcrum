//! Two solid things are never in one place.
//!
//! When the names of two equal things point at one body, one of the names is wrong. A can rode away on a belt, and the
//! can that already stood in the box was taken for it as well: both steps counted as done.

use crate::ObservedCluster;
use crate::tracker::assign::is_other_colour;
use crate::tracker::presence::alike;
use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};

/// Middles nearer than this share of the narrow width of the smaller one are inside each other. Things that touch are a
/// whole width apart, and a place is never this far off.
const INSIDE_SHARE: f32 = 0.6;
/// The heights of both share more than this part of the lower one.
const SAME_HEIGHT_SHARE: f32 = 0.4;

/// A middle and half sizes.
type Body = ([f32; 3], [f32; 3]);

fn overlap((p, a): Body, (q, b): Body) -> bool {
    let narrow = |h: [f32; 3]| 2.0 * h[0].min(h[1]);
    let far = (p[0] - q[0]).hypot(p[1] - q[1]);
    let shared = (p[2] + a[2]).min(q[2] + b[2]) - (p[2] - a[2]).max(q[2] - b[2]);
    far < INSIDE_SHARE * narrow(a).min(narrow(b))
        && shared > SAME_HEIGHT_SHARE * 2.0 * a[2].min(b[2])
}

fn is_believed_somewhere(s: &ObjectSlot) -> bool {
    s.visibility != VisibilityState::TrackingLost as u8
        && s.visibility != VisibilityState::HeldByGripper as u8
        && s.is_container == 0
}

/// Whether `c` is where `slot` is believed to be and might be just that thing.
pub(crate) fn is_place_of(c: &ObservedCluster, slot: &ObjectSlot) -> bool {
    is_believed_somewhere(slot)
        && alike(slot.half_extents, c.half_extents)
        && !is_other_colour(slot, c)
        && overlap(
            (c.centroid, c.half_extents),
            (slot.pos_world, slot.half_extents),
        )
}

/// Another thing that is believed in the very place of `slot`, so that at least one of the two is not there. `base` is
/// what it may stand in, like a plug in its socket.
pub fn shared_with<'a>(
    slot: &ObjectSlot,
    base: ObjectKey,
    all: &'a [ObjectSlot],
) -> Option<&'a ObjectSlot> {
    let body = |s: &ObjectSlot| (s.pos_world, s.half_extents);
    is_believed_somewhere(slot).then_some(())?;
    all.iter().find(|o| {
        o.key != slot.key
            && o.key != base
            && is_believed_somewhere(o)
            && overlap(body(slot), body(o))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn can(name: &str, x: f32, z: f32) -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label(name, 1),
            pos_world: [x, 0.0, z],
            half_extents: [0.021, 0.021, 0.032],
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        }
    }

    #[test]
    fn two_names_for_one_body_are_noticed() {
        let a = can("a", 0.339, 0.036);
        for (b, shared) in [
            (can("b", 0.332, 0.048), true),
            (can("b", 0.381, 0.036), false),
            (can("b", 0.339, 0.100), false),
        ] {
            assert!(shared_with(&a, b.key, &[a, b]).is_none(), "it stands in it");
            assert_eq!(
                shared_with(&a, ObjectKey::EMPTY, &[a, b]).is_some(),
                shared,
                "{b:?}"
            );
        }
    }

    #[test]
    fn a_thing_that_is_lost_or_in_the_hand_takes_no_place() {
        let a = can("a", 0.339, 0.036);
        for v in [
            VisibilityState::TrackingLost,
            VisibilityState::HeldByGripper,
        ] {
            let b = ObjectSlot {
                visibility: v as u8,
                ..can("b", 0.339, 0.036)
            };
            assert!(shared_with(&a, ObjectKey::EMPTY, &[a, b]).is_none());
        }
        let tray = ObjectSlot {
            is_container: 1,
            ..can("tray", 0.339, 0.036)
        };
        assert!(
            shared_with(&a, ObjectKey::EMPTY, &[a, tray]).is_none(),
            "it lies in it"
        );
    }
}
