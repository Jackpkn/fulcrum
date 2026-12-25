//! The part of a thing that was hidden when it was gripped.
//!
//! Between other things often only the top of a thing is in view. Until it hangs free it may reach down to the table,
//! so it is lifted and carried that much higher. Then the cameras see all of it, and its real height is taken over.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::pick::support_of;
use fulcrum_types::ObjectSlot;
use nalgebra::Vector3;

/// Points this far outside the known outline still belong to the hanging thing (m).
const FRINGE_M: f32 = 0.006;
/// A gap in height wider than this many voxels ends the thing.
const WIDEST_GAP_VOXELS: f32 = 2.5;

/// How far a thing may reach below what was seen of it (m). Nothing floats: if it rests on no known thing, its lower
/// part was hidden, and it may reach down to the table.
pub(crate) fn unseen_below(
    slots: &[ObjectSlot],
    slot: &ObjectSlot,
    table_z: f32,
    noise_m: f32,
) -> f64 {
    let gap = slot.pos_world[2] - slot.half_extents[2] - table_z;
    if gap <= noise_m || support_of(slots, slot).is_some() {
        return 0.0;
    }
    f64::from(gap)
}

/// The lowest height of a column of points that hangs down from `bottom` without a wide gap.
fn end_of_column(mut heights: Vec<f32>, bottom: f32, widest_gap: f32) -> f32 {
    heights.sort_by(|a, b| b.total_cmp(a));
    let mut end = bottom;
    for z in heights.into_iter().filter(|z| *z < bottom) {
        if end - z > widest_gap {
            break;
        }
        end = z;
    }
    end
}

impl SkillContext<'_> {
    /// Look at the lifted thing and correct its height if more of it hangs down than was known.
    pub(crate) fn see_what_hangs(&mut self, backend: &mut dyn RobotBackend) {
        if self.hangs_m <= 0.0 {
            return;
        }
        self.look(backend);
        self.sync_held_slot_pose(backend);
        let Some(mut held) = self.held else { return };
        let Some(slot) = self.mem.objects.get(held.key).copied() else {
            return;
        };
        let [x, y, z] = slot.pos_world;
        let (top, bottom) = (z + slot.half_extents[2], z - slot.half_extents[2]);
        let reach = held.radius_m + FRINGE_M;
        let voxel = self.cfg.spatial.voxel_size_m;
        let below = self.mem.esdf.occupied_entries().map(|(_, e)| e.center);
        let below = below.filter(|p| (p[0] - x).hypot(p[1] - y) < reach);
        let end = end_of_column(
            below.map(|p| p[2]).collect(),
            bottom,
            WIDEST_GAP_VOXELS * voxel,
        );
        let end = end.max(bottom - self.hangs_m as f32);
        self.hangs_m = 0.0;
        if bottom - end < voxel {
            return;
        }
        let half = 0.5 * (top - end);
        let hand = backend.forward_kinematics(&backend.state().q);
        let middle = Vector3::new(f64::from(x), f64::from(y), f64::from(end + half));
        let offset = hand.ee_rot.transpose() * (middle - hand.ee_pos);
        held.half_z_m = half;
        held.half_extents_local[2] = half;
        held.offset_ee_local = [offset.x, offset.y, offset.z].map(|v| v as f32);
        self.held = Some(held);
        if let Some(slot) = self.mem.objects.get_mut(held.key) {
            slot.half_extents[2] = half;
            slot.pos_world[2] = end + half;
        }
        self.mem.settled.forget(held.key);
        self.claim_payload_voxels(backend);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::ObjectKey;

    #[test]
    fn what_seems_to_float_may_reach_down_to_the_table() {
        let seen = ObjectSlot {
            key: ObjectKey::from_label("can", 1),
            pos_world: [0.5, 0.1, 0.069],
            half_extents: [0.022, 0.022, 0.009],
            ..Default::default()
        };
        assert!((unseen_below(&[seen], &seen, 0.0, 0.008) - 0.060).abs() < 1e-6);
        let below = ObjectSlot {
            key: ObjectKey::from_label("box", 1),
            pos_world: [0.5, 0.1, 0.030],
            half_extents: [0.04, 0.04, 0.030],
            ..Default::default()
        };
        assert_eq!(unseen_below(&[seen, below], &seen, 0.0, 0.008), 0.0);
        let on_the_table = ObjectSlot {
            pos_world: [0.5, 0.1, 0.012],
            ..seen
        };
        assert_eq!(unseen_below(&[], &on_the_table, 0.0, 0.008), 0.0);
    }

    #[test]
    fn a_column_ends_at_the_first_wide_gap() {
        let can = vec![0.13, 0.122, 0.114, 0.106, 0.09, 0.03, 0.02];
        assert_eq!(end_of_column(can, 0.118, 0.02), 0.09);
        assert_eq!(end_of_column(vec![0.05], 0.118, 0.02), 0.118);
    }
}
