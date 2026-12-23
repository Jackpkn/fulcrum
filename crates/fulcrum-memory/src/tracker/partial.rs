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

/// Largest part of a half-size that a first view may have missed (m).
const MAX_MISSED_M: f32 = 0.008;
/// Free space around a cluster that rules out a merged neighbour (m).
const ALONE_GAP_M: f32 = 0.02;

/// Largest share of a half-size that may stay out of view when only one object can explain it.
const MAX_LEFT_OUT_RATIO: f32 = 0.20;

fn nearly_fits(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    let size = sort3_extents_desc(slot.half_extents);
    let seen = sort3_extents_desc(c.half_extents);
    (0..3).all(|k| {
        let extra = seen[k] - size[k];
        extra > -MAX_LEFT_OUT_RATIO * size[k] && extra < MAX_MISSED_M
    })
}

/// Whether `c` can only be the missing `slot`, although the sizes differ a little because the first
/// view or this one left out an edge. The cluster must stand alone and fit no other known object. The
/// caller must already know that the old place is empty.
pub(super) fn is_only_explanation(
    slot: &ObjectSlot,
    c: &ObservedCluster,
    known: &[ObjectSlot],
    clusters: &[ObservedCluster],
) -> bool {
    let radius = |h: [f32; 3]| h[0].hypot(h[1]);
    let apart = |p: [f32; 3], h: [f32; 3]| {
        (p[0] - c.centroid[0]).hypot(p[1] - c.centroid[1])
            > radius(h) + radius(c.half_extents) + ALONE_GAP_M
    };
    let mine = |o: &ObservedCluster| o.centroid == c.centroid;
    nearly_fits(slot, c)
        && clusters
            .iter()
            .all(|o| mine(o) || apart(o.centroid, o.half_extents))
        && known.iter().filter(|o| o.key != slot.key).all(|o| {
            // A lost object is not at its last place, but it could be this cluster.
            let lost = o.visibility == VisibilityState::TrackingLost as u8;
            (lost || apart(o.pos_world, o.half_extents)) && !nearly_fits(o, c)
        })
}

/// The known half-sizes in the axis order of a newly fitted box, whose length may lie along either
/// horizontal axis. Without this, taking over its heading would turn a long object by 90 degrees.
pub(super) fn sizes_along(known: [f32; 3], fitted: [f32; 3]) -> [f32; 3] {
    if (known[0] < known[1]) == (fitted[0] < fitted[1]) {
        known
    } else {
        [known[1], known[0], known[2]]
    }
}

fn size_tol(known: f32) -> f32 {
    SIZE_TOL_RATIO * known + 0.5 * EDGE_TOL_M
}

/// Whether `c` also contains another known object's centre and is larger than this object, or matches
/// it only if it had tipped over: a stack seen in part can look like its base standing on edge.
/// If the object's old place may only be hidden, sharing the cluster is enough: part of the object
/// plus its neighbour can measure exactly like the whole object somewhere else.
pub(super) fn holds_another(
    slot: &ObjectSlot,
    c: &ObservedCluster,
    known: &[ObjectSlot],
    maybe_hidden: bool,
) -> bool {
    let size = sort3_extents_desc(slot.half_extents);
    let seen = sort3_extents_desc(c.half_extents);
    let grown = (0..3).any(|k| seen[k] > size[k] + size_tol(size[k]) + EDGE_TOL_M);
    let tipped = (c.half_extents[2] - slot.half_extents[2]).abs()
        > size_tol(slot.half_extents[2]) + EDGE_TOL_M;
    (grown || tipped || maybe_hidden)
        && known.iter().any(|o| {
            o.key != slot.key
                && o.visibility != VisibilityState::TrackingLost as u8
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

/// Centre of the known box after the smallest move that covers the points of `c` that no other
/// known object explains.
pub(super) fn covering_position(
    slot: &ObjectSlot,
    c: &ObservedCluster,
    cloud: &PointCloudSoA,
    known: &[ObjectSlot],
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
        let of_another = |p: [f32; 3]| {
            known.iter().any(|o| {
                let r = quat_to_world_to_local_rows(normalize_quat(o.quat_world));
                let d = [0, 1, 2].map(|k| p[k] - o.pos_world[k]);
                o.key != slot.key
                    && o.visibility != VisibilityState::TrackingLost as u8
                    && (0..3).all(|a| {
                        let along: f32 = (0..3).map(|k| r[3 * a + k] * d[k]).sum();
                        along.abs() <= o.half_extents[a] + EDGE_TOL_M
                    })
            })
        };
        if inside && !of_another(p) {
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
            let p = covering_position(&can(), &c, &cloud, &[]);
            assert!((p[0] - 0.59).hypot(p[1] + 0.30) < 1e-4, "{p:?}");
        }
    }

    #[test]
    fn a_visible_part_outside_the_box_pulls_the_box_just_enough() {
        let (c, cloud) = view(0.04, 0.0, 0.03);
        let p = covering_position(&can(), &c, &cloud, &[]);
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

    fn named(label: &str, pos: [f32; 3], half: [f32; 3]) -> ObjectSlot {
        ObjectSlot {
            key: fulcrum_types::ObjectKey::from_label(label, 1),
            pos_world: pos,
            quat_world: [1.0, 0.0, 0.0, 0.0],
            half_extents: half,
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        }
    }

    #[test]
    fn a_half_seen_stack_is_not_its_base_standing_on_edge() {
        let base = named("base", [0.593, 0.011, 0.025], [0.045, 0.045, 0.025]);
        let cube = named("cube", [0.595, 0.012, 0.074], [0.024; 3]);
        let blob = ObservedCluster {
            centroid: [0.606, 0.007, 0.042],
            half_extents: [0.047, 0.025, 0.045],
            quat: None,
            point_count: 60,
            mean_rgb: None,
        };
        assert!(is_full_view(&base, &blob));
        assert!(holds_another(&base, &blob, &[base, cube], false));
        assert!(
            !holds_another(&base, &blob, &[base], false),
            "a real fall is kept"
        );
    }

    #[test]
    fn half_an_object_and_its_neighbour_are_not_the_object_elsewhere() {
        let half = [0.068, 0.058, 0.028];
        let me = named("crate", [0.409, -0.114, 0.028], half);
        let cube = named("cube", [0.500, -0.127, 0.030], [0.021, 0.021, 0.030]);
        let blob = ObservedCluster {
            centroid: [0.456, -0.109, 0.030],
            half_extents: half,
            quat: None,
            point_count: 80,
            mean_rgb: None,
        };
        assert!(is_full_view(&me, &blob));
        assert!(holds_another(&me, &blob, &[me, cube], true));
        assert!(!holds_another(&me, &blob, &[me, cube], false), "seen empty");
        let gone = ObjectSlot {
            visibility: VisibilityState::TrackingLost as u8,
            ..cube
        };
        assert!(!holds_another(&me, &blob, &[me, gone], true), "a ghost");
    }

    #[test]
    fn a_size_measured_half_hidden_is_corrected_only_when_seen_alone() {
        let me = named("cube", [0.447, 0.126, 0.024], [0.023, 0.018, 0.024]);
        let whole = ObservedCluster {
            centroid: [0.503, 0.150, 0.024],
            half_extents: [0.024; 3],
            quat: None,
            point_count: 60,
            mean_rgb: None,
        };
        assert!(!is_full_view(&me, &whole));
        assert!(is_only_explanation(&me, &whole, &[me], &[whole]));
        let near = named("near", [0.560, 0.150, 0.024], [0.03; 3]);
        assert!(!is_only_explanation(&me, &whole, &[me, near], &[whole]));
        let twin = named("twin", [0.300, 0.300, 0.024], [0.024; 3]);
        assert!(
            !is_only_explanation(&me, &whole, &[me, twin], &[whole]),
            "could be the other cube"
        );
    }

    #[test]
    fn a_missing_bar_with_one_end_out_of_view_is_found_by_elimination() {
        let bar = named("bar", [0.418, 0.298, 0.022], [0.049, 0.018, 0.022]);
        let cube = named("cube", [0.438, 0.122, 0.024], [0.024; 3]);
        let seen = ObservedCluster {
            centroid: [0.393, 0.248, 0.022],
            half_extents: [0.018, 0.042, 0.022],
            quat: None,
            point_count: 58,
            mean_rgb: None,
        };
        assert!(!is_full_view(&bar, &seen));
        assert!(is_only_explanation(&bar, &seen, &[bar, cube], &[seen]));
        let lost_twin = ObjectSlot {
            visibility: VisibilityState::TrackingLost as u8,
            ..named("bar2", [0.6, 0.0, 0.022], bar.half_extents)
        };
        assert!(!is_only_explanation(
            &bar,
            &seen,
            &[bar, cube, lost_twin],
            &[seen]
        ));
        let turned = sizes_along(bar.half_extents, seen.half_extents);
        assert_eq!(turned, [0.018, 0.049, 0.022]);
    }

    #[test]
    fn a_neighbours_points_do_not_pull_the_box() {
        let me = can();
        let next = named("next", [0.66, -0.30, 0.04], [0.02, 0.02, 0.04]);
        let mut cloud = PointCloudSoA::with_capacity(64);
        for x in [0.565, 0.59, 0.615, 0.645, 0.66, 0.675] {
            cloud.push([x, -0.30, 0.04]);
        }
        let blob = ObservedCluster {
            centroid: [0.62, -0.30, 0.04],
            half_extents: [0.060, 0.028, 0.040],
            quat: None,
            point_count: 6,
            mean_rgb: None,
        };
        let alone = covering_position(&me, &blob, &cloud, &[]);
        let both = covering_position(&me, &blob, &cloud, &[next]);
        assert!(alone[0] - 0.59 > 0.02, "{alone:?}");
        assert!((both[0] - 0.59).abs() < 0.002, "{both:?}");
    }
}
