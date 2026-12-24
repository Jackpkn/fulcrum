//! Take what a thing stands on out of its outline.
//!
//! A thing on a belt, a mat or a low plate is one blob with whatever part of that surface the camera happened to
//! show, so its box comes out too wide and off its middle, differently in every picture. What sticks out at the
//! foot only, flat and low, is the support and not the thing.

use crate::known_bodies::points_of;
use crate::perception::fit_oriented_cluster;
use crate::segment::radius_components;
use crate::tracker::ObservedCluster;
use fulcrum_simd::PointCloudSoA;

/// Lower blobs than this have no foot to speak of (half height, m).
const LOWEST_HALF_M: f32 = 0.012;
/// The body is what reaches above this share of the height; the support stays below the smaller share.
const BODY: f32 = 0.5;
const FOOT: f32 = 0.4;
/// What sticks out less than this belongs to the thing (m).
const EDGE_M: f32 = 0.005;
/// A gap this wide separates things (m).
const GAP_M: f32 = 0.02;
/// Walls are thinner than this, and hollow things have nothing this close to their middle (half width, m).
const SOLID_M: f32 = 0.008;
const FEWEST_POINTS: usize = 12;
const FEWEST_FOOT_POINTS: usize = 3;

/// The same clusters, without the pieces of flat support round their feet.
pub fn without_support(
    clusters: &[ObservedCluster],
    cloud: &PointCloudSoA,
) -> Vec<ObservedCluster> {
    clusters
        .iter()
        .flat_map(|c| bodies_of(c, cloud).unwrap_or_else(|| vec![*c]))
        .collect()
}

/// What stands on a piece of support, one or several things that only the support holds together.
fn bodies_of(c: &ObservedCluster, cloud: &PointCloudSoA) -> Option<Vec<ObservedCluster>> {
    if c.half_extents[2] < LOWEST_HALF_M {
        return None;
    }
    let points = points_of(c, cloud);
    let bottom = c.centroid[2] - c.half_extents[2];
    let height = 2.0 * c.half_extents[2];
    let upper: Vec<[f32; 3]> = points
        .iter()
        .copied()
        .filter(|p| p[2] > bottom + BODY * height)
        .collect();
    if upper.len() < FEWEST_POINTS {
        return None;
    }
    let bodies = match apart(&upper, bottom) {
        Some(several) => several,
        None => vec![fit_oriented_cluster(&upper, bottom)?],
    };
    let mut foot: Vec<f32> = points
        .iter()
        .filter(|p| bodies.iter().all(|b| is_beside(b, **p)))
        .map(|p| p[2])
        .collect();
    if foot.len() < FEWEST_FOOT_POINTS {
        return None;
    }
    foot.sort_by(f32::total_cmp);
    let level = foot[foot.len() * 9 / 10];
    if level > bottom + FOOT * height {
        return None;
    }
    let one = bodies.len() == 1;
    let on_support = |body: ObservedCluster| {
        let top = body.centroid[2] + body.half_extents[2];
        ObservedCluster {
            centroid: [body.centroid[0], body.centroid[1], 0.5 * (top + level)],
            half_extents: [
                body.half_extents[0],
                body.half_extents[1],
                0.5 * (top - level),
            ],
            // The mean colour of several things is the colour of none.
            mean_rgb: c.mean_rgb.filter(|_| one),
            ..body
        }
    };
    Some(bodies.into_iter().map(on_support).collect())
}

fn is_beside(body: &ObservedCluster, p: [f32; 3]) -> bool {
    let [w, _, _, z] = body.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let (s, k) = (2.0 * z.atan2(w)).sin_cos();
    let d = [p[0] - body.centroid[0], p[1] - body.centroid[1]];
    let local = [d[0] * k + d[1] * s, d[1] * k - d[0] * s];
    (0..2).any(|i| local[i].abs() > body.half_extents[i] + EDGE_M)
}

/// The things that `upper` consists of, if wide gaps lie between them. Walls, rims and other hollow shapes are
/// pieces of one thing even where the view of them is broken.
fn apart(upper: &[[f32; 3]], bottom: f32) -> Option<Vec<ObservedCluster>> {
    let parts: Vec<Vec<[f32; 3]>> = radius_components(upper, GAP_M)
        .into_iter()
        .filter(|part| part.len() >= FEWEST_POINTS)
        .map(|part| part.into_iter().map(|i| upper[i]).collect())
        .collect();
    if parts.len() < 2 {
        return None;
    }
    parts
        .iter()
        .map(|part| fit_oriented_cluster(part, bottom).filter(|b| is_solid(b, part)))
        .collect()
}

fn is_solid(body: &ObservedCluster, points: &[[f32; 3]]) -> bool {
    let off = |p: &[f32; 3]| (p[0] - body.centroid[0]).hypot(p[1] - body.centroid[1]);
    body.half_extents[0].min(body.half_extents[1]) > SOLID_M
        && points.iter().any(|p| off(p) < SOLID_M)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points on the outside of an upright box from `lo` to `hi`.
    fn block(cloud: &mut PointCloudSoA, lo: [f32; 3], hi: [f32; 3]) {
        let n = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / 0.004).round() as i32);
        for i in 0..=n[0] {
            for j in 0..=n[1] {
                for k in 0..=n[2] {
                    let side = i == 0 || i == n[0] || j == 0 || j == n[1] || k == n[2];
                    if side {
                        let at = [i, j, k].map(|v| v as f32 * 0.004);
                        cloud.push([lo[0] + at[0], lo[1] + at[1], lo[2] + at[2]]);
                    }
                }
            }
        }
    }

    fn whole(cloud: &PointCloudSoA) -> ObservedCluster {
        let points: Vec<_> = (0..cloud.len())
            .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
            .collect();
        fit_oriented_cluster(&points, 0.0).unwrap()
    }

    #[test]
    fn a_block_on_a_belt_keeps_its_own_size_and_place() {
        let mut cloud = PointCloudSoA::default();
        block(&mut cloud, [0.48, 0.0, 0.014], [0.52, 0.04, 0.058]);
        // A piece of the belt beside it.
        block(&mut cloud, [0.52, -0.02, 0.012], [0.57, 0.05, 0.014]);
        let seen = whole(&cloud);
        assert!(seen.half_extents[0].max(seen.half_extents[1]) > 0.03);
        let c = without_support(&[seen], &cloud)[0];
        assert!(
            (c.centroid[0] - 0.5).abs() < 0.003 && (c.centroid[1] - 0.02).abs() < 0.003,
            "{c:?}"
        );
        assert!(
            c.half_extents[0] < 0.023 && c.half_extents[1] < 0.023,
            "{c:?}"
        );
        assert!(
            (c.centroid[2] - c.half_extents[2] - 0.014).abs() < 0.003,
            "{c:?}"
        );
    }

    #[test]
    fn a_plain_block_and_a_mug_with_its_handle_stay_whole() {
        let mut cloud = PointCloudSoA::default();
        block(&mut cloud, [0.48, 0.0, 0.0], [0.52, 0.04, 0.08]);
        let plain = whole(&cloud);
        assert_eq!(
            without_support(&[plain], &cloud)[0].half_extents,
            plain.half_extents
        );
        block(&mut cloud, [0.52, 0.016, 0.02], [0.544, 0.024, 0.06]);
        let mug = whole(&cloud);
        assert_eq!(
            without_support(&[mug], &cloud)[0].half_extents,
            mug.half_extents
        );
    }

    #[test]
    fn two_blocks_joined_only_by_the_belt_are_two() {
        let mut cloud = PointCloudSoA::default();
        block(&mut cloud, [0.48, 0.0, 0.014], [0.52, 0.04, 0.058]);
        block(&mut cloud, [0.48, 0.14, 0.014], [0.52, 0.18, 0.058]);
        block(&mut cloud, [0.48, 0.04, 0.012], [0.52, 0.14, 0.014]);
        let c = without_support(&[whole(&cloud)], &cloud);
        assert_eq!(c.len(), 2, "{c:?}");
        for b in c {
            assert!(b.half_extents[0].max(b.half_extents[1]) < 0.024, "{b:?}");
        }
    }

    #[test]
    fn the_walls_of_an_open_box_stay_one() {
        let mut cloud = PointCloudSoA::default();
        block(&mut cloud, [0.40, 0.0, 0.0], [0.408, 0.16, 0.05]);
        block(&mut cloud, [0.50, 0.0, 0.0], [0.508, 0.16, 0.05]);
        block(&mut cloud, [0.40, 0.0, 0.0], [0.508, 0.16, 0.004]);
        assert_eq!(without_support(&[whole(&cloud)], &cloud).len(), 1);
    }
}
