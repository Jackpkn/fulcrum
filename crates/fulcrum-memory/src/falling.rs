//! Nothing floats: what leaves the hand is soon on whatever is below it.
//!
//! A can slipped from the hand into its box and stood there beside another one. It was still believed 5 cm up in the
//! air, was not recognised, and the robot came back and pulled it out again.

use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};

/// A top this much higher than the underside still carries the thing: heights are known to about this (m).
const HEIGHT_ERROR_M: f32 = 0.015;

/// Height of whatever carries a thing at `at` whose underside was at `bottom`.
fn ground_under(
    slots: &[ObjectSlot],
    key: ObjectKey,
    at: [f32; 2],
    bottom: f32,
    table_z: f32,
) -> f32 {
    let unknown = [
        VisibilityState::HeldByGripper as u8,
        VisibilityState::TrackingLost as u8,
    ];
    let below = slots.iter().filter(|s| {
        let near = (s.pos_world[0] - at[0]).hypot(s.pos_world[1] - at[1]);
        s.key != key
            && !unknown.contains(&s.visibility)
            && near < s.half_extents[0].min(s.half_extents[1])
    });
    let height = |s: &ObjectSlot| match s.is_container {
        0 => s.pos_world[2] + s.half_extents[2],
        _ => s.pos_world[2] - s.half_extents[2],
    };
    below
        .map(height)
        .filter(|z| *z < bottom + HEIGHT_ERROR_M)
        .fold(table_z, f32::max)
}

/// Believe that the thing `key` fell straight down to what is below it.
pub fn let_fall(slots: &mut [ObjectSlot], key: ObjectKey, table_z: f32) {
    let Some(i) = slots.iter().position(|s| s.key == key) else {
        return;
    };
    let ObjectSlot {
        pos_world: [x, y, z],
        half_extents: [_, _, half],
        ..
    } = slots[i];
    let rest = ground_under(slots, key, [x, y], z - half, table_z) + half;
    slots[i].pos_world[2] = z.min(rest);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(label: &str, pos_world: [f32; 3], half_extents: [f32; 3]) -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label(label, 1),
            pos_world,
            half_extents,
            ..Default::default()
        }
    }

    fn can(x: f32, z: f32) -> ObjectSlot {
        slot("can", [x, 0.2, z], [0.021, 0.021, 0.032])
    }

    fn fallen(mut slots: Vec<ObjectSlot>) -> f32 {
        let key = slots[0].key;
        let_fall(&mut slots, key, 0.0);
        slots[0].pos_world[2]
    }

    #[test]
    fn it_lands_in_the_box_below_and_not_on_its_rim() {
        let mut open_box = slot("box", [0.34, 0.2, 0.030], [0.06, 0.08, 0.024]);
        open_box.is_container = 1;
        let other = slot("other", [0.30, 0.2, 0.038], [0.02, 0.02, 0.032]);
        assert!((fallen(vec![can(0.36, 0.085), open_box, other]) - 0.038).abs() < 1e-6);
    }

    #[test]
    fn it_lands_on_a_block_or_on_the_table() {
        let block = slot("block", [0.36, 0.2, 0.022], [0.022; 3]);
        assert!((fallen(vec![can(0.36, 0.200), block]) - 0.076).abs() < 1e-6);
        assert!((fallen(vec![can(0.50, 0.200), block]) - 0.032).abs() < 1e-6);
    }

    #[test]
    fn it_never_goes_up() {
        assert_eq!(fallen(vec![can(0.36, 0.030)]), 0.030);
    }
}
