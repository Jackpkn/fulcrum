//! From a pixel or a place somebody points at to a thing the robot can take.

use crate::hands::{Hands, gap};
use fulcrum_memory::pointed::measure;
use fulcrum_memory::tracker::ObservedCluster;
use fulcrum_mujoco::Photo;

/// The picture everybody points in.
pub(crate) const CAMERA: &str = "overhead_cam";
pub(crate) const PICTURE: [usize; 2] = [800, 600];

/// A thing covers at least this many pixels, and at most this share of the picture: more is the table.
const FEWEST_PIXELS: usize = 40;
const LARGEST_SHARE: f64 = 0.1;
/// Points in one small square of pixels that lie deeper than the nearest one by more than this are behind it.
const SQUARE: usize = 6;
const BEHIND_M: f32 = 0.015;
/// A finger tip covers this much around the place it points at (m).
const FINGER_M: f64 = 0.006;

/// The thing at `pixel` of `photo`, which was taken together with the last look of the hands. Nothing if nothing
/// can be made out there.
pub(crate) fn look_at(hands: &Hands, photo: &Photo, pixel: [f32; 2]) -> Option<ObservedCluster> {
    let mask = photo.region(pixel);
    let covered = mask.iter().filter(|m| **m).count();
    if covered < FEWEST_PIXELS || covered as f64 > LARGEST_SHARE * mask.len() as f64 {
        return None;
    }
    let points = in_front(photo, &mask, hands);
    let table_z = hands.kernel.mem.esdf.table_z().unwrap_or(0.0);
    measure(&points, photo.colour_of(&mask), hands.cloud(), table_z)
}

/// What lies on top at this place on the table, as a finger would show it.
pub(crate) fn at_place(hands: &Hands, photo: &Photo, at: [f64; 2]) -> Option<ObservedCluster> {
    let cloud = hands.cloud();
    let under_finger = (0..cloud.len())
        .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
        .filter(|p| gap([p[0].into(), p[1].into()], at) < FINGER_M);
    let top = under_finger.max_by(|a, b| a[2].total_cmp(&b[2]))?;
    look_at(hands, photo, photo.pixel_of(top)?.map(|v| v as f32))
}

/// Measured points that the picture shows under the mask, without those hidden behind others.
fn in_front(photo: &Photo, mask: &[bool], hands: &Hands) -> Vec<[f32; 3]> {
    let wide = photo.width.div_ceil(SQUARE);
    let mut nearest = vec![f32::MAX; wide * photo.height.div_ceil(SQUARE)];
    let cloud = hands.cloud();
    let mut under = Vec::new();
    for i in 0..cloud.len() {
        let p = [cloud.x[i], cloud.y[i], cloud.z[i]];
        let Some([u, v]) = photo.pixel_of(p).map(|px| px.map(|c| c as usize)) else {
            continue;
        };
        let square = v / SQUARE * wide + u / SQUARE;
        let depth = photo.depth_of(p);
        nearest[square] = nearest[square].min(depth);
        if mask[v * photo.width + u] {
            under.push((p, square, depth));
        }
    }
    under.retain(|(_, square, depth)| *depth <= nearest[*square] + BEHIND_M);
    under.into_iter().map(|(p, ..)| p).collect()
}
