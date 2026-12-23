//! Take what a thing stands on out of its outline.
//!
//! A thing on a belt, a mat or a low plate is one blob with whatever part of that surface the camera happened to
//! show, so its box comes out too wide and off its middle, differently in every picture. What sticks out at the
//! foot only, flat and low, is the support and not the thing.

use crate::known_bodies::points_of;
use crate::perception::fit_oriented_cluster;
use crate::tracker::ObservedCluster;
use fulcrum_simd::PointCloudSoA;

/// Lower blobs than this have no foot to speak of (half height, m).
const LOWEST_HALF_M: f32 = 0.012;
/// The body is what reaches above this share of the height; the support stays below the smaller share.
const BODY: f32 = 0.5;
const FOOT: f32 = 0.4;
/// What sticks out less than this belongs to the thing (m).
const EDGE_M: f32 = 0.005;
const FEWEST_POINTS: usize = 12;
const FEWEST_FOOT_POINTS: usize = 3;

/// The same clusters, without the pieces of flat support round their feet.
pub fn without_support(
    clusters: &[ObservedCluster],
    cloud: &PointCloudSoA,
) -> Vec<ObservedCluster> {
    clusters
        .iter()
        .map(|c| body_of(c, cloud).unwrap_or(*c))
        .collect()
}

fn body_of(c: &ObservedCluster, cloud: &PointCloudSoA) -> Option<ObservedCluster> {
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
    let body = fit_oriented_cluster(&upper, bottom)?;
    let [w, _, _, z] = body.quat?;
    let (s, k) = (2.0 * z.atan2(w)).sin_cos();
    let mut foot: Vec<f32> = points
        .iter()
        .filter(|p| {
            let d = [p[0] - body.centroid[0], p[1] - body.centroid[1]];
            let local = [d[0] * k + d[1] * s, d[1] * k - d[0] * s];
            (0..2).any(|i| local[i].abs() > body.half_extents[i] + EDGE_M)
        })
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
    let top = body.centroid[2] + body.half_extents[2];
    Some(ObservedCluster {
        centroid: [body.centroid[0], body.centroid[1], 0.5 * (top + level)],
        half_extents: [
            body.half_extents[0],
            body.half_extents[1],
            0.5 * (top - level),
        ],
        mean_rgb: c.mean_rgb,
        ..body
    })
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
}
