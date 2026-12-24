//! Points that go by the name of a thing and belong to something else.
//!
//! A name reaches a centimetre beyond the sides of a thing, since the cameras may see it a little beside its place. A
//! wall that stands closer than that gets the name as well. But the wall goes on where the thing ends, and a thing
//! that was seen a little beside its place does not.

use crate::SparseEsdf;
use crate::registry::rotate_vec_by_quat;
use fulcrum_types::{ObjectKey, ObjectSlot};
use std::collections::{HashMap, HashSet};

type Cell = (i32, i32, i32);

/// How far (m) a point is from the box of a thing, 0 inside.
fn beside(slot: &ObjectSlot, p: [f32; 3]) -> f32 {
    let [w, x, y, z] = slot.quat_world;
    let off = [0, 1, 2].map(|k| p[k] - slot.pos_world[k]);
    let off = rotate_vec_by_quat([w, -x, -y, -z], off);
    let beyond = |k: usize| (off[k].abs() - slot.half_extents[k]).max(0.0);
    (beyond(0).powi(2) + beyond(1).powi(2) + beyond(2).powi(2)).sqrt()
}

/// Neighbours at the same height: everything is joined through the ground it stands on.
fn around((x, y, z): Cell) -> impl Iterator<Item = Cell> {
    (-1..=1).flat_map(move |i| (-1..=1).map(move |j| (x + i, y + j, z)))
}

impl SparseEsdf {
    /// Everything measured that is not `thing`, with its owner: what has another name or none, and what goes by the
    /// name of the thing, lies outside of it and is joined to what is not the thing.
    pub fn apart_from(
        &self,
        thing: &ObjectSlot,
        slots: &[ObjectSlot],
    ) -> Vec<([f32; 3], ObjectKey)> {
        let mut others = Vec::new();
        let mut doubtful: HashMap<Cell, [f32; 3]> = HashMap::new();
        let mut reached: HashSet<Cell> = HashSet::new();
        for (cell, e) in self.occupied_entries() {
            // Points taken in before the thing got its name have none of their own.
            let owner = match e.owner.is_empty() {
                true => self.owner_of(e.center, slots),
                false => e.owner,
            };
            if owner != thing.key {
                others.push((e.center, owner));
                reached.insert(cell);
            } else if beside(thing, e.center) > self.quantization_error_m() {
                doubtful.insert(cell, e.center);
            }
        }
        let mut open: Vec<Cell> = doubtful.keys().copied().collect();
        open.retain(|c| around(*c).any(|n| reached.contains(&n)));
        while let Some(cell) = open.pop() {
            if let Some(p) = doubtful.remove(&cell) {
                others.push((p, ObjectKey::EMPTY));
                open.extend(around(cell).filter(|n| doubtful.contains_key(n)));
            }
        }
        others
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_simd::PointCloudSoA;
    use fulcrum_types::{SpatialConfig, VisibilityState};

    fn can() -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label("can", 1),
            pos_world: [0.5, 0.0, 0.04],
            half_extents: [0.020, 0.020, 0.030],
            quat_world: [1.0, 0.0, 0.0, 0.0],
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        }
    }

    fn map_of(points: impl Iterator<Item = [f32; 3]>) -> SparseEsdf {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.002, 0.006, 0.016, 1);
        let mut map = SparseEsdf::new(&cfg.unwrap());
        let mut cloud = PointCloudSoA::with_capacity(512);
        points.for_each(|p| cloud.push(p));
        map.update_from_cloud(&cloud, &[can()], 0);
        map
    }

    /// A wall along y whose near side is this far from the middle of the can.
    fn wall(off: f32, half_length: f32) -> impl Iterator<Item = [f32; 3]> {
        let steps = (half_length / 0.002) as i32;
        (-steps..=steps).flat_map(move |k| {
            (0..12).map(move |h| [0.5 + off, 0.002 * k as f32, 0.02 + 0.003 * h as f32])
        })
    }

    #[test]
    fn a_wall_beside_a_thing_is_not_the_thing_though_it_has_its_name() {
        let map = map_of(wall(0.029, 0.08));
        let named = map.occupied_entries().filter(|(_, e)| e.owner == can().key);
        assert!(named.count() > 0, "the wall is close enough to be named");
        let all = map.occupied_entries().count();
        assert_eq!(map.apart_from(&can(), &[can()]).len(), all);
    }

    #[test]
    fn a_thing_seen_beside_its_place_is_still_itself() {
        let map = map_of(wall(0.029, 0.020));
        assert!(map.occupied_entries().count() > 0);
        assert_eq!(map.apart_from(&can(), &[can()]), []);
    }
}
