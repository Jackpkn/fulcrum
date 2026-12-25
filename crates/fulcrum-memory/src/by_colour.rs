//! Looking for a lost thing among others by its colour.
//!
//! A person puts a thing on a heap: the depth pictures show one body, and the thing is nowhere. But the robot knows
//! what it looks for. The pixels with its colour are measured, and a body of its size among them may be it. Whether
//! it is decides the tracker, which also knows what else was there before.

use crate::pointed::{GAP_M, measure};
use crate::segment::radius_components;
use crate::tracker::assign::colour_of;
use crate::tracker::partial::MAX_MISSED_M;
use crate::tracker::presence::alike;
use crate::tracker::{ObservedCluster, sort3_extents_desc};
use crate::{DepthPerceptionConfig, WorldMemory};
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA, unproject_depth_mask_robot};
use fulcrum_types::{ObjectSlot, VisibilityState};

/// Shading changes the brightness of one thing down to this share, and its hue by this much.
const DARKER: f32 = 0.45;
const HUE_TOL: f32 = 0.05;
/// Red, green and blue together below this are too dark to have a hue.
const DARK: f32 = 0.2;
/// What is found this near to something the depth pictures show by itself is that very thing (m).
const SAME_PLACE_M: f32 = 0.015;

/// A side of a thing (half of it) is measured this well (m).
const SIZE_TOL_M: f32 = 0.005;
/// Points of a thing may be measured this far below its bottom (m).
const BELOW_M: f32 = 0.008;

/// A depth picture, its colours (none for a camera that has no colours) and the camera.
pub type ColourView<'a> = (&'a [f32], &'a [u8], &'a DepthCameraSpec);

/// Brightness, and the shares of red, green and blue in it.
fn tone(c: [f32; 3]) -> (f32, [f32; 3]) {
    let c = c.map(|v| v + 1.0 / 255.0);
    let sum: f32 = c.iter().sum();
    (sum, c.map(|v| v / sum))
}

/// Whether `c` may be `known` in another light.
pub fn is_shade_of(c: [f32; 3], known: [f32; 3]) -> bool {
    let ((l, a), (m, b)) = (tone(c), tone(known));
    l.min(m) > DARKER * l.max(m) && (0..3).all(|k| (a[k] - b[k]).abs() < HUE_TOL)
}

/// Whether `c` may be `known` in the shade of the arm. A shadow takes the brightness and leaves the hue; in the dark
/// anything may be anything.
pub(crate) fn has_hue_of(c: [f32; 3], known: [f32; 3]) -> bool {
    let ((light, a), (_, b)) = (tone(c), tone(known));
    light < DARK || (0..3).all(|k| (a[k] - b[k]).abs() < HUE_TOL)
}

/// Points of everything with a colour that `fits`, the robot left out. Of `every` so many pixels in a row one is used.
pub(crate) fn points_coloured(
    views: &[ColourView<'_>],
    fits: impl Fn([f32; 3]) -> bool,
    every: i32,
    robot: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
) -> Vec<[f32; 3]> {
    let mut found = PointCloudSoA::with_capacity(256);
    for (depth, rgb, cam) in views.iter().filter(|v| v.1.len() == 3 * v.0.len()) {
        let mask: Vec<u8> = rgb
            .chunks_exact(3)
            .map(|p| [p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0))
            .map(|c| fits(c).into())
            .collect();
        if mask.contains(&1) {
            let cam = &DepthCameraSpec {
                stride_px: every * cam.stride_px.max(1),
                ..**cam
            };
            unproject_depth_mask_robot(
                depth,
                Some(&mask),
                cam,
                cfg.ws_min,
                cfg.ws_max,
                robot,
                cfg.robot_pad_m,
                &mut found,
            );
        }
    }
    (0..found.len())
        .map(|i| [found.x[i], found.y[i], found.z[i]])
        .collect()
}

/// Largest difference between a side of the known thing and what was measured, and all three together (half sizes, m).
/// Whoever named it may have seen a part of it, so it may well be larger than known.
fn misfit(slot: &ObjectSlot, body: &ObservedCluster) -> (f32, f32) {
    let known = sort3_extents_desc(slot.half_extents);
    let seen = sort3_extents_desc(body.half_extents);
    let off = [0, 1, 2].map(|k| {
        let missed = (seen[k] - known[k]).clamp(0.0, MAX_MISSED_M - SIZE_TOL_M);
        (known[k] + missed - seen[k]).abs()
    });
    (off[0].max(off[1]).max(off[2]), off.iter().sum())
}

/// What `body` is if it is `slot`. How far down it reaches is often not seen in a heap, but its top is, and its size is
/// known: it lies on one of its sides.
fn as_known(
    slot: &ObjectSlot,
    body: ObservedCluster,
    (lowest_seen, top): (f32, f32),
) -> Option<ObservedCluster> {
    let [x, y, _] = body.centroid;
    let [a, b, _] = body.half_extents;
    let resting = |h: f32| ObservedCluster {
        centroid: [x, y, top - h],
        half_extents: [a, b, h],
        ..body
    };
    std::iter::once(body)
        .chain(slot.half_extents.map(resting))
        .filter(|b| misfit(slot, b).0 < SIZE_TOL_M)
        .filter(|b| lowest_seen > b.centroid[2] - b.half_extents[2] - BELOW_M)
        .min_by(|a, b| misfit(slot, a).1.total_cmp(&misfit(slot, b).1))
}

/// The bodies among `points` that have the size of `slot`, without those that already are one of the `clusters`.
fn bodies_like(
    slot: &ObjectSlot,
    points: &[[f32; 3]],
    colour: [f32; 3],
    cloud: &PointCloudSoA,
    table_z: f32,
    clusters: &[ObservedCluster],
) -> Vec<ObservedCluster> {
    let is_new = |body: &ObservedCluster| {
        clusters.iter().all(|c| {
            let far = (0..3).map(|k| (c.centroid[k] - body.centroid[k]).powi(2));
            far.sum::<f32>().sqrt() > SAME_PLACE_M || !alike(c.half_extents, body.half_extents)
        })
    };
    radius_components(points, GAP_M)
        .into_iter()
        .map(|body| body.into_iter().map(|i| points[i]).collect::<Vec<_>>())
        .filter_map(|body| {
            let heights = || body.iter().map(|p| p[2]);
            let (lowest, top) = (
                heights().fold(f32::MAX, f32::min),
                heights().fold(f32::MIN, f32::max),
            );
            as_known(slot, measure(&body, colour, cloud, table_z)?, (lowest, top))
        })
        .filter(is_new)
        .collect()
}

impl WorldMemory {
    /// Bodies that may be things the robot has lost sight of, although `clusters` do not show them by themselves.
    pub fn lost_among_others(
        &self,
        views: &[ColourView<'_>],
        robot: &CapsuleSetSoA,
        cfg: &DepthPerceptionConfig,
        cloud: &PointCloudSoA,
        table_z: f32,
        clusters: &[ObservedCluster],
    ) -> Vec<ObservedCluster> {
        let is_lost = |s: &&ObjectSlot| {
            s.visibility == VisibilityState::TrackingLost as u8
                || s.visibility == VisibilityState::MovedUnconfirmed as u8
        };
        let slots = self.objects.active_slots().iter().filter(is_lost);
        let mut found: Vec<ObservedCluster> = Vec::new();
        for slot in slots {
            let Some(colour) = colour_of(&slot.visual_sig) else {
                continue;
            };
            let points = points_coloured(views, |c| is_shade_of(c, colour), 1, robot, cfg);
            // Two equal things may be looked for: each body is there only once.
            let known = [clusters, &found].concat();
            found.extend(bodies_like(slot, &points, colour, cloud, table_z, &known));
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PURPLE: [f32; 3] = [0.63, 0.33, 0.67];

    #[test]
    fn a_shadow_changes_the_brightness_but_not_the_colour() {
        assert!(is_shade_of(PURPLE.map(|v| 0.6 * v), PURPLE));
        assert!(
            !is_shade_of(PURPLE.map(|v| 0.3 * v), PURPLE),
            "too dark to tell"
        );
        assert!(!is_shade_of([0.2, 0.5, 0.9], PURPLE));
        assert!(!is_shade_of([0.7; 3], PURPLE), "grey");
        assert!(has_hue_of(PURPLE.map(|v| 0.3 * v), PURPLE), "deep shade");
        assert!(!has_hue_of([0.2, 0.5, 0.9], PURPLE));
    }

    fn top(half: [f32; 2], z: f32) -> Vec<[f32; 3]> {
        let n = |h: f32| (h / 0.004) as i32;
        let (a, b) = (n(half[0]), n(half[1]));
        (-a..=a)
            .flat_map(|i| (-b..=b).map(move |j| [0.5 + 0.004 * i as f32, 0.004 * j as f32, z]))
            .collect()
    }

    /// A block lies on a wider one: only its size tells it from other things of its colour.
    #[test]
    fn only_a_body_of_the_known_size_may_be_the_lost_thing() {
        let (upper, lower) = (top([0.02, 0.02], 0.09), top([0.036, 0.036], 0.05));
        let mut cloud = PointCloudSoA::with_capacity(1024);
        upper.iter().chain(&lower).for_each(|p| cloud.push(*p));
        let slot = |half_extents| ObjectSlot {
            half_extents,
            ..Default::default()
        };
        let find = |half, known: &[ObservedCluster]| {
            bodies_like(&slot(half), &upper, PURPLE, &cloud, 0.0, known)
        };
        let found = find([0.02; 3], &[]);
        assert_eq!(found.len(), 1, "the block on top");
        assert!((found[0].centroid[2] - 0.07).abs() < 0.005, "{found:?}");
        assert!(find([0.045, 0.03, 0.02], &[]).is_empty(), "another size");
        assert!(find([0.02; 3], &found).is_empty(), "seen by itself anyway");
    }

    /// Nothing shows how far down it reaches: what is below is as wide as itself.
    #[test]
    fn the_height_of_a_known_thing_follows_from_its_top() {
        let upper = top([0.02, 0.02], 0.09);
        let mut cloud = PointCloudSoA::with_capacity(256);
        upper.iter().for_each(|p| cloud.push(*p));
        let slot = ObjectSlot {
            half_extents: [0.03, 0.02, 0.02],
            ..Default::default()
        };
        let found = bodies_like(&slot, &upper, PURPLE, &cloud, 0.0, &[]);
        assert_eq!(found.len(), 1);
        assert!((found[0].centroid[2] - 0.06).abs() < 0.003, "{found:?}");
    }
}
