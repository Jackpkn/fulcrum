//! Rigid-body reasoning for incomplete views.
//!
//! A hand or neighbour can hide part of an object but cannot shrink it. So a cluster smaller than the
//! known object does not measure its centre: it only says "the object covers these points". The best
//! update is the smallest move of the known box that covers them, usually none.

use super::{ObservedCluster, sort3_extents_desc};
use crate::registry::{normalize_quat, quat_to_world_to_local_rows, rotate_vec_by_quat};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{ObjectSlot, VisibilityState};

/// Hidden share of a dimension above which the centre of the view is no longer the object's centre.
const MAX_HIDDEN_RATIO: f32 = 0.02;
/// Excess size allowed in a complete view.
const SIZE_TOL_RATIO: f32 = 0.08;
/// Depth sampling error of a cluster edge (m).
const EDGE_TOL_M: f32 = 0.004;
/// Share of points ignored at each end, against stray depth samples.
const TRIM: f32 = 0.02;

/// Whether `c` shows the whole object and nothing else. Sorted sizes make this independent of toppling.
/// A box fitted to an incomplete view is often turned and too long, so excess length counts too.
pub(crate) fn is_full_view(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    let known = sort3_extents_desc(slot.half_extents);
    let seen = sort3_extents_desc(c.half_extents);
    (0..3).all(|k| {
        let short = known[k] - seen[k];
        short < MAX_HIDDEN_RATIO * known[k] + 0.5 * EDGE_TOL_M && -short < size_tol(known[k])
    })
}

fn size_tol(known: f32) -> f32 {
    SIZE_TOL_RATIO * known + 0.5 * EDGE_TOL_M
}

/// Whether `c` is larger than the object and also contains another known object's centre.
pub(super) fn holds_another(slot: &ObjectSlot, c: &ObservedCluster, known: &[ObjectSlot]) -> bool {
    let size = sort3_extents_desc(slot.half_extents);
    let seen = sort3_extents_desc(c.half_extents);
    let grown = (0..3).any(|k| seen[k] > size[k] + size_tol(size[k]) + EDGE_TOL_M);
    grown
        && known.iter().any(|o| {
            o.key != slot.key
                && (0..3).all(|k| {
                    (o.pos_world[k] - c.centroid[k]).abs() < c.half_extents[k] + EDGE_TOL_M
                })
        })
}

/// Mark clusters inside the held object's box (with room for the fingers) as taken, except those
/// sitting where a free object is known to be, such as the base it is being lowered onto.
pub(super) fn claim_held(
    held: &ObjectSlot,
    known: &[ObjectSlot],
    clusters: &[ObservedCluster],
    used: &mut [bool],
) {
    let gate_xy = held.half_extents[0].max(held.half_extents[1]) + 0.025;
    let gate_z = held.half_extents[2] + 0.030;
    for (c, u) in clusters.iter().zip(used) {
        let dxy = (c.centroid[0] - held.pos_world[0]).hypot(c.centroid[1] - held.pos_world[1]);
        let near = dxy <= gate_xy && (c.centroid[2] - held.pos_world[2]).abs() <= gate_z;
        let of_another = known.iter().any(|o| {
            o.visibility != VisibilityState::HeldByGripper as u8
                && (0..3).all(|k| (o.pos_world[k] - c.centroid[k]).abs() < o.half_extents[k])
        });
        *u |= near && !of_another;
    }
}

/// Smallest shift of the interval `[-half, half]` that covers `[lo, hi]`.
fn covering_shift(lo: f32, hi: f32, half: f32) -> f32 {
    let half = half + EDGE_TOL_M;
    if hi - lo > 2.0 * half {
        0.5 * (lo + hi)
    } else {
        (hi - half).max(0.0) + (lo + half).min(0.0)
    }
}

/// Centre of the known box after the smallest move that covers the points of `c`.
pub(super) fn covering_position(
    slot: &ObjectSlot,
    c: &ObservedCluster,
    cloud: &PointCloudSoA,
) -> [f32; 3] {
    let ex = rotate_vec_by_quat(slot.quat_world, [1.0, 0.0, 0.0]);
    let n = ex[0].hypot(ex[1]).max(1e-6);
    let (cy, sy) = (ex[0] / n, ex[1] / n);
    let to_cluster =
        quat_to_world_to_local_rows(normalize_quat(c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0])));
    let mut local: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for i in 0..cloud.len() {
        let p = [cloud.x[i], cloud.y[i], cloud.z[i]];
        let d = [0, 1, 2].map(|k| p[k] - c.centroid[k]);
        let inside = (0..3).all(|r| {
            let along: f32 = (0..3).map(|k| to_cluster[3 * r + k] * d[k]).sum();
            along.abs() <= c.half_extents[r] + 0.5 * EDGE_TOL_M
        });
        if inside {
            let (dx, dy) = (p[0] - slot.pos_world[0], p[1] - slot.pos_world[1]);
            local[0].push(dx * cy + dy * sy);
            local[1].push(-dx * sy + dy * cy);
        }
    }
    let [u, v] = [0, 1].map(|k| {
        let l = &mut local[k];
        if l.is_empty() {
            return 0.0;
        }
        l.sort_by(f32::total_cmp);
        let trim = (l.len() as f32 * TRIM) as usize;
        covering_shift(l[trim], l[l.len() - 1 - trim], slot.half_extents[k])
    });
    let dz = c.centroid[2] - slot.pos_world[2];
    let z = covering_shift(
        dz - c.half_extents[2],
        dz + c.half_extents[2],
        slot.half_extents[2],
    );
    [
        slot.pos_world[0] + u * cy - v * sy,
        slot.pos_world[1] + u * sy + v * cy,
        slot.pos_world[2] + z,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn can() -> ObjectSlot {
        ObjectSlot {
            pos_world: [0.59, -0.30, 0.04],
            quat_world: [1.0, 0.0, 0.0, 0.0],
            half_extents: [0.028, 0.028, 0.040],
            ..Default::default()
        }
    }

    /// The can's points with x in `[lo, hi]`, after moving it by `dx`, and the box fitted to them.
    fn view(dx: f32, lo: f32, hi: f32) -> (ObservedCluster, PointCloudSoA) {
        let mut cloud = PointCloudSoA::with_capacity(1024);
        let mut pts = Vec::new();
        for a in 0..60 {
            for r in [0.012, 0.020, 0.028] {
                for z in [0.02, 0.05, 0.08] {
                    let (s, c) = (a as f32 * 0.10472).sin_cos();
                    let p = [0.59 + dx + r * c, -0.30 + r * s, z];
                    if (lo..=hi).contains(&(p[0] - 0.59 - dx)) {
                        cloud.push(p);
                        pts.push(p);
                    }
                }
            }
        }
        let c = crate::perception::fit_oriented_cluster(&pts, 0.0).expect("fit");
        (c, cloud)
    }

    #[test]
    fn hiding_part_of_the_object_does_not_move_it() {
        for lo in [-0.01, 0.0, 0.01] {
            let (c, cloud) = view(0.0, lo, 0.03);
            assert!(!is_full_view(&can(), &c), "{c:?}");
            let p = covering_position(&can(), &c, &cloud);
            assert!((p[0] - 0.59).hypot(p[1] + 0.30) < 1e-4, "{p:?}");
        }
    }

    #[test]
    fn a_visible_part_outside_the_box_pulls_the_box_just_enough() {
        let (c, cloud) = view(0.04, 0.0, 0.03);
        let p = covering_position(&can(), &c, &cloud);
        assert!((p[0] - 0.626).abs() < 0.002, "{p:?}");
    }

    #[test]
    fn a_fallen_can_is_a_full_view() {
        let fallen = ObservedCluster {
            centroid: [0.6, -0.3, 0.028],
            half_extents: [0.040, 0.027, 0.028],
            quat: None,
            point_count: 50,
            mean_rgb: None,
        };
        assert!(is_full_view(&can(), &fallen));
    }
}
