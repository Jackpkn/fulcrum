//! Explain one depth blob as several known objects that touch.
//!
//! Depth alone cannot separate touching bodies without colour. But sizes are measured when an object
//! is tagged and rigid objects keep them. So a blob as tall as two known objects last believed to be
//! right there is a stack, and a blob that is exactly a known object once its neighbours' boxes are
//! taken out is that object pushed against them.

use crate::perception::fit_oriented_cluster;
use crate::registry::{normalize_quat, quat_to_world_to_local_rows};
use crate::tracker::ObservedCluster;
use crate::tracker::partial::{completed, is_full_view};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{ObjectSlot, VisibilityState};

/// Allowed error between the blob's height and the sum of the two known heights.
const HEIGHT_TOL_M: f32 = 0.012;
/// How far outside the blob's footprint a believed centre may lie.
const CENTRE_TOL_M: f32 = 0.02;
const FOOTPRINT_TOL_M: f32 = 0.012;
/// Points this close to the cut may belong to either body.
const CUT_BAND_M: f32 = 0.005;
/// How far an object may have moved since it was last seen alone.
const MOVED_REACH_M: f32 = 0.10;
const MIN_PART_POINTS: usize = 8;

fn footprint_radius(half: [f32; 3]) -> f32 {
    half[0].hypot(half[1])
}

/// Best (lower, upper) pair of known objects that explains `c`, if any.
fn stacked_pair<'s>(
    c: &ObservedCluster,
    slots: &'s [ObjectSlot],
) -> Option<(&'s ObjectSlot, &'s ObjectSlot)> {
    let radius = footprint_radius(c.half_extents);
    let here = |s: &&ObjectSlot| {
        let d = (s.pos_world[0] - c.centroid[0]).hypot(s.pos_world[1] - c.centroid[1]);
        s.visibility != VisibilityState::TrackingLost as u8 && d < radius + CENTRE_TOL_M
    };
    let mut best: Option<(f32, &ObjectSlot, &ObjectSlot)> = None;
    for lower in slots.iter().filter(here) {
        if lower.visibility == VisibilityState::HeldByGripper as u8 {
            continue;
        }
        for upper in slots.iter().filter(here) {
            // The belief must already have `upper` above `lower`; side by side is not a stack.
            if upper.key == lower.key || upper.pos_world[2] <= lower.pos_world[2] {
                continue;
            }
            let height_err =
                (c.half_extents[2] - lower.half_extents[2] - upper.half_extents[2]).abs() * 2.0;
            let widest =
                footprint_radius(lower.half_extents).max(footprint_radius(upper.half_extents));
            // A box fitted at the wrong yaw is too large, but no side exceeds the circumradius.
            let side = c.half_extents[0].max(c.half_extents[1]);
            if height_err > HEIGHT_TOL_M || side > widest + FOOTPRINT_TOL_M {
                continue;
            }
            if best.is_none_or(|(e, _, _)| height_err < e) {
                best = Some((height_err, lower, upper));
            }
        }
    }
    best.map(|(_, l, u)| (l, u))
}

fn split(
    c: &ObservedCluster,
    lower: &ObjectSlot,
    cloud: &PointCloudSoA,
) -> Option<[ObservedCluster; 2]> {
    let base = c.centroid[2] - c.half_extents[2];
    let cut = base + 2.0 * lower.half_extents[2];
    let radius = footprint_radius(c.half_extents) + CUT_BAND_M;
    let mut below = Vec::new();
    let mut above = Vec::new();
    for i in 0..cloud.len() {
        let p = [cloud.x[i], cloud.y[i], cloud.z[i]];
        let inside = (p[0] - c.centroid[0]).hypot(p[1] - c.centroid[1]) < radius
            && p[2] > base + CUT_BAND_M
            && p[2] < c.centroid[2] + c.half_extents[2] + CUT_BAND_M;
        if inside && p[2] > cut + CUT_BAND_M {
            above.push(p);
        } else if inside {
            below.push(p);
        }
    }
    if below.len() < MIN_PART_POINTS || above.len() < MIN_PART_POINTS {
        return None;
    }
    Some([
        fit_oriented_cluster(&below, base)?,
        fit_oriented_cluster(&above, cut)?,
    ])
}

/// Points of `c`, in world coordinates.
pub(crate) fn points_of(c: &ObservedCluster, cloud: &PointCloudSoA) -> Vec<[f32; 3]> {
    let q = normalize_quat(c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]));
    (0..cloud.len())
        .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
        .filter(|&p| in_box(p, c.centroid, q, c.half_extents, 0.5 * CUT_BAND_M))
        .collect()
}

fn in_box(p: [f32; 3], centre: [f32; 3], quat: [f32; 4], half: [f32; 3], pad: f32) -> bool {
    let r = quat_to_world_to_local_rows(quat);
    let d = [0, 1, 2].map(|k| p[k] - centre[k]);
    (0..3).all(|a| {
        let along: f32 = (0..3).map(|k| r[3 * a + k] * d[k]).sum();
        along.abs() <= half[a] + pad
    })
}

/// Split a blob into a known object that moved against its neighbours, and those neighbours.
fn split_touching(
    c: &ObservedCluster,
    slots: &[ObjectSlot],
    cloud: &PointCloudSoA,
) -> Option<Vec<ObservedCluster>> {
    let free = |s: &&ObjectSlot| {
        s.visibility != VisibilityState::HeldByGripper as u8
            && s.visibility != VisibilityState::TrackingLost as u8
    };
    if slots.iter().any(|s| is_full_view(s, c)) {
        return None;
    }
    let inside: Vec<&ObjectSlot> = slots
        .iter()
        .filter(free)
        .filter(|s| {
            let q = normalize_quat(c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]));
            // Only its top may be in the blob: the rest is hidden behind the walls of a box.
            let [x, y, z] = s.pos_world;
            let up = s.half_extents[2] + c.half_extents[2];
            let at = [x, y, c.centroid[2]];
            (z - c.centroid[2]).abs() < up && in_box(at, c.centroid, q, c.half_extents, CUT_BAND_M)
        })
        .collect();
    if inside.is_empty() {
        return None;
    }
    let base = c.centroid[2] - c.half_extents[2];
    let points = points_of(c, cloud);
    let belongs = |p: [f32; 3], s: &ObjectSlot| {
        in_box(
            p,
            s.pos_world,
            normalize_quat(s.quat_world),
            s.half_extents,
            CUT_BAND_M,
        )
    };
    let reach = footprint_radius(c.half_extents) + MOVED_REACH_M;
    slots.iter().filter(free).find_map(|moved| {
        let d = (moved.pos_world[0] - c.centroid[0]).hypot(moved.pos_world[1] - c.centroid[1]);
        let others: Vec<_> = inside.iter().filter(|s| s.key != moved.key).collect();
        if d > reach || others.is_empty() {
            return None;
        }
        let rest: Vec<_> = points
            .iter()
            .copied()
            .filter(|&p| !others.iter().any(|s| belongs(p, s)))
            .collect();
        let body = fit_oriented_cluster(&rest, base).map(|b| completed(moved, &b));
        let body = body.filter(|b| is_full_view(moved, b))?;
        let mut parts = vec![body];
        for s in others {
            let own: Vec<_> = points.iter().copied().filter(|&p| belongs(p, s)).collect();
            parts.extend(fit_oriented_cluster(
                &own,
                s.pos_world[2] - s.half_extents[2],
            ));
        }
        Some(parts)
    })
}

/// Replace every blob that is a stack of two known objects, or known objects in contact, by its parts.
pub fn separate_known_bodies(
    clusters: &[ObservedCluster],
    slots: &[ObjectSlot],
    cloud: &PointCloudSoA,
) -> Vec<ObservedCluster> {
    clusters
        .iter()
        .flat_map(|c| {
            let parts = stacked_pair(c, slots).and_then(|(lower, _)| split(c, lower, cloud));
            match parts {
                Some(two) => two.to_vec(),
                None => split_touching(c, slots, cloud).unwrap_or_else(|| vec![*c]),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::ObjectKey;

    fn slot(label: &str, pos: [f32; 3], half: [f32; 3]) -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label(label, 1),
            pos_world: pos,
            quat_world: [1.0, 0.0, 0.0, 0.0],
            half_extents: half,
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        }
    }

    /// Top face and side walls of a box, 6 mm grid.
    fn push_box(cloud: &mut PointCloudSoA, c: [f32; 3], h: [f32; 3]) {
        let n = |e: f32| (2.0 * e / 0.006).ceil() as i32;
        let at = |e: f32, i: i32, n: i32| -e + 2.0 * e * i as f32 / n as f32;
        let (nx, ny, nz) = (n(h[0]), n(h[1]), n(h[2]));
        for ix in 0..=nx {
            for iy in 0..=ny {
                for iz in 0..=nz {
                    if iz == nz || ix == 0 || ix == nx || iy == 0 || iy == ny {
                        cloud.push([
                            c[0] + at(h[0], ix, nx),
                            c[1] + at(h[1], iy, ny),
                            c[2] + at(h[2], iz, nz),
                        ]);
                    }
                }
            }
        }
    }

    const BASE: [f32; 3] = [0.045, 0.045, 0.025];
    const CUBE: [f32; 3] = [0.024, 0.024, 0.024];

    #[test]
    fn a_known_stack_is_seen_as_two_objects_with_their_own_sizes() {
        let mut cloud = PointCloudSoA::with_capacity(4096);
        push_box(&mut cloud, [0.58, 0.0, 0.025], BASE);
        push_box(&mut cloud, [0.59, 0.01, 0.074], CUBE);
        let blob = ObservedCluster {
            centroid: [0.58, 0.0, 0.049],
            half_extents: [0.045, 0.045, 0.049],
            quat: None,
            point_count: cloud.len() as u32,
            mean_rgb: None,
        };
        let slots = [
            slot("base", [0.58, 0.0, 0.025], BASE),
            slot("cube", [0.585, 0.0, 0.080], CUBE),
        ];
        let parts = separate_known_bodies(&[blob], &slots, &cloud);
        assert_eq!(parts.len(), 2);
        for (part, (pos, half)) in parts
            .iter()
            .zip([([0.58, 0.0, 0.025], BASE), ([0.59, 0.01, 0.074], CUBE)])
        {
            for k in 0..3 {
                assert!((part.centroid[k] - pos[k]).abs() < 0.006, "{part:?}");
                assert!((part.half_extents[k] - half[k]).abs() < 0.006, "{part:?}");
            }
        }
        // The same blob with the cube believed elsewhere stays whole.
        let away = [slots[0], slot("cube", [0.40, 0.2, 0.024], CUBE)];
        assert_eq!(separate_known_bodies(&[blob], &away, &cloud).len(), 1);
    }

    #[test]
    fn an_object_pushed_against_a_neighbour_is_found_again() {
        let crate_half = [0.071, 0.061, 0.028];
        let mut cloud = PointCloudSoA::with_capacity(4096);
        push_box(&mut cloud, [0.370, -0.143, 0.028], crate_half);
        push_box(&mut cloud, [0.465, -0.150, 0.024], CUBE);
        let pts: Vec<_> = (0..cloud.len())
            .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
            .collect();
        let blob = fit_oriented_cluster(&pts, 0.0).expect("fit");
        let slots = [
            slot("crate", [0.390, -0.260, 0.028], crate_half),
            slot("cube", [0.465, -0.150, 0.024], CUBE),
        ];
        let parts = separate_known_bodies(&[blob], &slots, &cloud);
        assert_eq!(parts.len(), 2, "{parts:?}");
        let c = parts[0].centroid;
        assert!((c[0] - 0.370).hypot(c[1] + 0.143) < 0.006, "{parts:?}");
    }

    #[test]
    fn a_single_object_next_to_another_is_not_split() {
        let mut cloud = PointCloudSoA::with_capacity(4096);
        push_box(&mut cloud, [0.58, 0.0, 0.025], BASE);
        let blob = fit_oriented_cluster(
            &(0..cloud.len())
                .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
                .collect::<Vec<_>>(),
            0.0,
        )
        .expect("fit");
        let slots = [
            slot("base", [0.58, 0.0, 0.025], BASE),
            slot("cube", [0.585, 0.0, 0.080], CUBE),
        ];
        assert_eq!(separate_known_bodies(&[blob], &slots, &cloud).len(), 1);
    }

    /// In a box only the tops of two cans beside each other are in view by themselves.
    #[test]
    fn two_that_touch_are_told_apart_by_their_tops() {
        let half = [0.021, 0.021, 0.032];
        let (a, b) = ([0.316, 0.226, 0.038], [0.364, 0.228, 0.038]);
        let mut cloud = PointCloudSoA::default();
        for [x, y, _] in [a, b] {
            push_box(&mut cloud, [x, y, 0.060], [0.021, 0.021, 0.010]);
        }
        let both = ObservedCluster {
            centroid: [0.340, 0.227, 0.060],
            half_extents: [0.045, 0.022, 0.010],
            quat: None,
            point_count: 200,
            mean_rgb: None,
        };
        let slots = [slot("a", a, half), slot("b", b, half)];
        let parts = separate_known_bodies(&[both], &slots, &cloud);
        assert_eq!(parts.len(), 2, "{parts:?}");
        assert!((parts[0].centroid[0] - parts[1].centroid[0]).abs() > 0.04);
    }
}
