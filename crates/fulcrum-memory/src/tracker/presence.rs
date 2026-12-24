//! Is a thing still where it was?

use super::sort3_extents_desc;
use crate::registry::{quat_to_world_to_local_rows, rotate_vec_by_quat};
use fulcrum_simd::{PointCloudSoA, count_points_in_obb};
use fulcrum_types::ObjectSlot;

/// Share of a thing's height, from below, in which points may just as well belong to what it stands on.
const SUPPORT_SHARE: f32 = 0.25;
const UPRIGHT: f32 = 0.95;
/// Sizes of one thing in two pictures differ by up to this share, and this much (m).
const ALIKE_SHARE: f32 = 0.3;
const ALIKE_M: f32 = 0.005;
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

pub(crate) fn alike(a: [f32; 3], b: [f32; 3]) -> bool {
    let (a, b) = (sort3_extents_desc(a), sort3_extents_desc(b));
    (0..3).all(|k| (a[k] - b[k]).abs() < ALIKE_SHARE * a[k].max(b[k]) + ALIKE_M)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::{ObjectKey, VisibilityState};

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
}
