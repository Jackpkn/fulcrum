//! A thing somebody points at, although the depth pictures do not show it as one thing by itself.
//!
//! Whoever points knows from the picture which points belong together. Its size and place are measured from those
//! points, and once it has a name the tracker keeps it apart from what it touches (`known_bodies`).

use crate::WorldMemory;
use crate::perception::fit_oriented_cluster;
use crate::segment::radius_components;
use crate::tracker::ObservedCluster;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{MaterialClass, ObjectKey, SafetyFault};

/// Points farther apart than this are on different things (m).
pub(crate) const GAP_M: f32 = 0.012;
/// What a thing stands on is looked for beside its outline: nearer are its own sides, farther away other things (m).
const BESIDE_M: [f32; 2] = [0.005, 0.020];
/// A support shows at least this many points at one level.
const LEVEL_POINTS: usize = 5;
const THINNEST_M: f32 = 0.006;
/// Depth error of a support's height (m).
const LEVEL_M: f32 = 0.003;
const FEWEST_POINTS: usize = 12;
const TILT_LIMIT_RAD: f32 = 0.35;

/// Measure the largest connected thing among `points`. `cloud` is the whole picture, to see what it stands on.
pub fn measure(
    points: &[[f32; 3]],
    rgb: [f32; 3],
    cloud: &PointCloudSoA,
    table_z: f32,
) -> Option<ObservedCluster> {
    let largest = radius_components(points, GAP_M).into_iter().next()?;
    if largest.len() < FEWEST_POINTS {
        return None;
    }
    let body: Vec<[f32; 3]> = largest.into_iter().map(|i| points[i]).collect();
    let foot = support_beside(&body, cloud).unwrap_or(table_z);
    let mut thing = fit_oriented_cluster(&body, foot)?;
    // The box is fitted down to the table by itself only; here the support is known.
    let top = thing.centroid[2] + thing.half_extents[2];
    thing.centroid[2] = 0.5 * (top + foot);
    thing.half_extents[2] = 0.5 * (top - foot);
    thing.mean_rgb = Some(rgb);
    Some(thing)
}

/// The highest level beside the outline that is not above the lowest point seen of the thing itself.
fn support_beside(body: &[[f32; 3]], cloud: &PointCloudSoA) -> Option<f32> {
    let height = |by: fn(f32, f32) -> f32, from| body.iter().map(|p| p[2]).fold(from, by);
    let (lowest, top) = (height(f32::min, f32::MAX), height(f32::max, f32::MIN));
    let limit = (lowest + LEVEL_M).min(top - THINNEST_M);
    let beside = |q: &[f32; 3]| {
        let gap = |p: &[f32; 3]| (p[0] - q[0]).hypot(p[1] - q[1]);
        let nearest = body.iter().map(gap).fold(f32::MAX, f32::min);
        (BESIDE_M[0]..BESIDE_M[1]).contains(&nearest)
    };
    let mut levels: Vec<f32> = (0..cloud.len())
        .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
        .filter(|q| q[2] <= limit && beside(q))
        .map(|q| q[2])
        .collect();
    levels.sort_by(|a, b| b.total_cmp(a));
    let flat = |w: &&[f32]| w[0] - w[LEVEL_POINTS - 1] < LEVEL_M;
    levels.windows(LEVEL_POINTS).find(flat).map(|w| w[0])
}

impl WorldMemory {
    /// Give a measured thing a name. From now on it is tracked like every named thing.
    pub fn tag_thing(
        &mut self,
        label: &str,
        thing: &ObservedCluster,
        now_ns: u64,
    ) -> Result<ObjectKey, SafetyFault> {
        let key = self.objects.upsert_object(
            label,
            1,
            thing.centroid,
            thing.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]),
            thing.half_extents,
            MaterialClass::Unknown,
            0.0,
            TILT_LIMIT_RAD,
            false,
            now_ns,
        )?;
        if let Some(rgb) = thing.mean_rgb {
            self.objects.set_visual_rgb(key, rgb);
        }
        self.settled.forget(key);
        Ok(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Top and sides of a box, 4 mm apart.
    fn surface(centre: [f32; 2], half: f32, bottom: f32, top: f32) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        let n = (2.0 * half / 0.004) as i32;
        let along = |i: i32| -half + 0.004 * i as f32;
        for i in 0..=n {
            for j in 0..=n {
                out.push([centre[0] + along(i), centre[1] + along(j), top]);
            }
            let mut z = bottom;
            while z < top {
                out.push([centre[0] + along(i), centre[1] - half, z]);
                z += 0.004;
            }
        }
        out
    }

    fn cloud(parts: &[&[[f32; 3]]]) -> PointCloudSoA {
        let mut c = PointCloudSoA::with_capacity(1024);
        for p in parts.iter().flat_map(|p| p.iter()) {
            c.x.push(p[0]);
            c.y.push(p[1]);
            c.z.push(p[2]);
        }
        c
    }

    #[test]
    fn a_thing_that_touches_another_gets_its_own_size() {
        let can = surface([0.50, 0.0], 0.02, 0.004, 0.06);
        let wall = surface([0.54, 0.0], 0.02, 0.004, 0.045);
        let all = cloud(&[&can, &wall]);
        let t = measure(&can, [0.2, 0.4, 0.9], &all, 0.0).expect("enough points");
        assert!((t.centroid[0] - 0.50).abs() < 0.003, "{t:?}");
        assert!((t.half_extents[2] - 0.030).abs() < 0.003, "{t:?}");
    }

    #[test]
    fn the_upper_of_two_stands_on_the_lower() {
        let lower = surface([0.5, 0.0], 0.025, 0.004, 0.044);
        let upper = surface([0.5, 0.0], 0.018, 0.046, 0.090);
        let all = cloud(&[&lower, &upper]);
        let t = measure(&upper, [0.3, 0.8, 0.8], &all, 0.0).expect("enough points");
        let bottom = t.centroid[2] - t.half_extents[2];
        assert!((bottom - 0.044).abs() < 0.004, "{t:?}");
    }

    #[test]
    fn its_own_unseen_side_is_no_support() {
        let can = surface([0.5, 0.0], 0.02, 0.008, 0.06);
        let top: Vec<_> = can.iter().filter(|p| p[2] > 0.045).copied().collect();
        let t = measure(&top, [0.2, 0.4, 0.9], &cloud(&[&can]), 0.0).expect("enough points");
        assert!((t.half_extents[2] - 0.030).abs() < 0.003, "{t:?}");
    }

    #[test]
    fn a_far_speck_of_the_same_colour_does_not_count() {
        let mut points = surface([0.5, 0.0], 0.02, 0.004, 0.04);
        points.push([0.7, 0.2, 0.03]);
        let t = measure(&points, [1.0, 0.0, 0.0], &cloud(&[&points]), 0.0).expect("a thing");
        assert!(t.half_extents[0] < 0.025, "{t:?}");
        assert!(measure(&points[..5], [1.0; 3], &cloud(&[&points]), 0.0).is_none());
    }
}
