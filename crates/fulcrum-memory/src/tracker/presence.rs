//! Is a thing still where it was, and could something seen elsewhere be it?

use super::{ObservedCluster, compute_visual_signature, signature_l2, sort3_extents_desc};
use crate::registry::{quat_to_world_to_local_rows, rotate_vec_by_quat};
use fulcrum_simd::{PointCloudSoA, count_points_in_obb};
use fulcrum_types::{ObjectSlot, VisibilityState};

/// Share of a thing's height, from below, in which points may just as well belong to what it stands on.
const SUPPORT_SHARE: f32 = 0.25;
const UPRIGHT: f32 = 0.95;
/// A thing seen this close to a known one is that one, unless the asking thing was even closer (m).
const ITS_PLACE_M: f32 = 0.06;
/// Sizes of one thing in two pictures differ by up to this share, and this much (m).
const ALIKE_SHARE: f32 = 0.3;
const ALIKE_M: f32 = 0.005;
/// Signature differences smaller than this are noise.
const SAME_LOOKS: f32 = 0.008;
/// Largest signature difference between two pictures of one thing, seen in part or in another light.
const LIKE_IT: f32 = 0.08;
/// So long a thing must be missed before the rest of the scene is searched for it by elimination (ns).
pub(super) const MISSED_NS: u64 = 300_000_000;

/// Whether at least `fewest` points show the thing at its place. A belt, a socket or a box floor under it does not.
pub(super) fn is_there(cloud: &PointCloudSoA, slot: &ObjectSlot, pad: f32, fewest: u32) -> bool {
    let rows = quat_to_world_to_local_rows(slot.quat_world);
    let [a, b, h] = slot.half_extents;
    let upright = rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0])[2] > UPRIGHT;
    let (from, to) = if upright {
        ((2.0 * SUPPORT_SHARE - 1.0) * h, h + pad)
    } else {
        (-h - pad, h + pad)
    };
    let [x, y, z] = slot.pos_world;
    let middle = [x, y, z + 0.5 * (from + to)];
    let half = [a + pad, b + pad, 0.5 * (to - from)];
    count_points_in_obb(cloud, middle, rows, half).0 >= fewest
}

/// Whether `c` is rather another known thing that looks like `slot`: it lies at that one's place and does not look
/// more like `slot` than like that one (two things of one size but different colours may have been swapped).
pub(super) fn is_a_known_twin(
    slot: &ObjectSlot,
    c: &ObservedCluster,
    known: &[ObjectSlot],
) -> bool {
    let far = |s: &ObjectSlot| {
        let d = (0..3).map(|k| (s.pos_world[k] - c.centroid[k]).powi(2));
        d.sum::<f32>().sqrt()
    };
    let nearest = far(slot).min(ITS_PLACE_M);
    let looks = compute_visual_signature(c.centroid, c.half_extents, c.mean_rgb);
    let unlike = |s: &ObjectSlot| signature_l2(&s.visual_sig, &looks);
    known.iter().any(|o| {
        o.key != slot.key
            && o.visibility != VisibilityState::TrackingLost as u8
            && far(o) < nearest
            && alike(o.half_extents, c.half_extents)
            && unlike(o) <= unlike(slot) + SAME_LOOKS
    })
}

/// The one thing in view that can be the missing `slot`, because everything else is accounted for: nobody claims it
/// (`taken`), it looks like `slot`, and every known thing that looks alike is at its own place.
pub(super) fn left_over(
    slot: &ObjectSlot,
    clusters: &[ObservedCluster],
    looks: &[[f32; 8]],
    taken: &[bool],
    known: &[ObjectSlot],
) -> Option<usize> {
    let placed = [VisibilityState::Visible, VisibilityState::HeldByGripper].map(|v| v as u8);
    let all_placed = known
        .iter()
        .filter(|o| o.key != slot.key && alike(o.half_extents, slot.half_extents))
        .filter(|o| signature_l2(&o.visual_sig, &slot.visual_sig) < LIKE_IT)
        .all(|o| placed.contains(&o.visibility));
    let mut fits = (0..clusters.len()).filter(|&i| {
        !taken[i]
            && clusters[i].point_count > 0
            && alike(slot.half_extents, clusters[i].half_extents)
            && signature_l2(&slot.visual_sig, &looks[i]) < LIKE_IT
    });
    let only = fits.next()?;
    (all_placed && fits.next().is_none()).then_some(only)
}

pub(crate) fn alike(a: [f32; 3], b: [f32; 3]) -> bool {
    let (a, b) = (sort3_extents_desc(a), sort3_extents_desc(b));
    (0..3).all(|k| (a[k] - b[k]).abs() < ALIKE_SHARE * a[k].max(b[k]) + ALIKE_M)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::ObjectKey;

    const CAN: [f32; 3] = [0.021, 0.021, 0.032];

    fn can(name: &str, x: f32, y: f32) -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label(name, 1),
            pos_world: [x, y, 0.038],
            half_extents: CAN,
            quat_world: [1.0, 0.0, 0.0, 0.0],
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        }
    }

    fn seen(x: f32, y: f32) -> ObservedCluster {
        ObservedCluster {
            centroid: [x, y, 0.038],
            half_extents: CAN,
            quat: None,
            point_count: 100,
            mean_rgb: None,
        }
    }

    fn sheet(z: f32) -> PointCloudSoA {
        let mut cloud = PointCloudSoA::with_capacity(121);
        for i in 0..121 {
            let (a, b) = ((i % 11) as f32 - 5.0, (i / 11) as f32 - 5.0);
            cloud.push([0.5 + 0.004 * a, 0.004 * b, z]);
        }
        cloud
    }

    #[test]
    fn the_belt_under_a_thing_does_not_show_that_it_is_still_there() {
        assert!(!is_there(&sheet(0.007), &can("a", 0.5, 0.0), 0.008, 4));
        assert!(is_there(&sheet(0.070), &can("a", 0.5, 0.0), 0.008, 4));
    }

    #[test]
    fn a_can_already_in_the_box_is_not_the_lost_one() {
        let (lost, first) = (can("lost", 0.57, -0.10), can("first", 0.335, 0.215));
        let known = [lost, first];
        assert!(is_a_known_twin(&lost, &seen(0.345, 0.220), &known));
        assert!(!is_a_known_twin(&first, &seen(0.345, 0.220), &known));
        assert!(!is_a_known_twin(&lost, &seen(0.45, 0.0), &known));
    }

    fn left(
        slot: &ObjectSlot,
        clusters: &[ObservedCluster],
        known: &[ObjectSlot],
    ) -> Option<usize> {
        let sig = |c: &ObservedCluster| compute_visual_signature(c.centroid, c.half_extents, None);
        let looks: Vec<_> = clusters.iter().map(sig).collect();
        let taken: Vec<bool> = clusters
            .iter()
            .map(|c| is_a_known_twin(slot, c, known))
            .collect();
        left_over(slot, clusters, &looks, &taken, known)
    }

    fn signed(mut s: ObjectSlot) -> ObjectSlot {
        s.visual_sig = compute_visual_signature(s.pos_world, s.half_extents, None);
        s
    }

    #[test]
    fn what_is_left_when_all_others_are_accounted_for_is_the_lost_thing() {
        // It was measured too narrow, and has a twin that is in view at its own place.
        let mut lost = can("lost", 0.553, -0.014);
        lost.half_extents[0] = 0.014;
        let (lost, twin) = (signed(lost), signed(can("twin", 0.544, 0.068)));
        let view = [seen(0.544, 0.068), seen(0.552, -0.075)];
        assert_eq!(left(&lost, &view, &[lost, twin]), Some(1));
    }

    #[test]
    fn two_that_could_be_it_are_not_guessed_between() {
        let lost = signed(can("lost", 0.553, -0.014));
        let view = [seen(0.544, 0.068), seen(0.552, -0.075)];
        assert_eq!(left(&lost, &view, &[lost]), None);
    }

    #[test]
    fn a_missing_twin_could_be_it_just_as_well() {
        let lost = signed(can("lost", 0.553, -0.014));
        let mut twin = signed(can("twin", 0.60, 0.30));
        twin.visibility = VisibilityState::TrackingLost as u8;
        assert_eq!(left(&lost, &[seen(0.552, -0.075)], &[lost, twin]), None);
    }
}
