//! The colour of a point in space, from a camera that really sees it.
//!
//! The arm often stands between a camera and a thing that another camera still sees. The first one's picture then has
//! the colour of the arm at that place: a blue can turned grey each time the hand came near, and was not believed to
//! be the can any more.

use crate::perception::sample_point;
use fulcrum_simd::DepthCameraSpec;

/// A camera sees a point if it measured no more than this beside the point's distance (m).
const SAME_DEPTH_M: f32 = 0.015;

#[derive(Clone, Copy)]
struct Picture<'a> {
    rgb: &'a [u8],
    /// Without it nothing is known about what stands in between.
    depth: Option<&'a [f32]>,
    cam: &'a DepthCameraSpec,
}

/// All pictures that have colours, the most trusted one first.
#[derive(Clone, Default)]
pub(crate) struct Sight<'a>(Vec<Picture<'a>>);

impl<'a> Sight<'a> {
    /// One picture that nothing stands in front of.
    pub fn plain(picture: Option<(&'a [u8], &'a DepthCameraSpec)>) -> Self {
        let depth = None;
        Self(
            picture
                .map(|(rgb, cam)| Picture { rgb, depth, cam })
                .into_iter()
                .collect(),
        )
    }

    pub fn of(pictures: impl Iterator<Item = (&'a [u8], &'a [f32], &'a DepthCameraSpec)>) -> Self {
        let picture = |(rgb, depth, cam)| Picture {
            rgb,
            depth: Some(depth),
            cam,
        };
        Self(pictures.map(picture).collect())
    }

    pub fn is_blind(&self) -> bool {
        self.0.is_empty()
    }

    /// Red, green and blue at `p`, or nothing if no camera with colours sees it.
    pub fn colour_at(&self, p: [f32; 3]) -> Option<[f32; 3]> {
        self.0.iter().find_map(|v| {
            let (pixel, far_m) = sample_point(p, v.cam)?;
            let shows = |d: &[f32]| {
                d.get(pixel)
                    .is_some_and(|m| (m - far_m).abs() < SAME_DEPTH_M)
            };
            let rgb = v.rgb.get(3 * pixel..3 * pixel + 3)?;
            v.depth
                .is_none_or(shows)
                .then(|| [rgb[0], rgb[1], rgb[2]].map(|c| f32::from(c) / 255.0))
        })
    }

    /// Mean colour of a body, if a camera sees any of it.
    pub fn mean(&self, points: &[[f32; 3]]) -> Option<[f32; 3]> {
        let seen: Vec<[f32; 3]> = points.iter().filter_map(|p| self.colour_at(*p)).collect();
        let n = seen.len() as f32;
        (n > 0.0).then(|| [0, 1, 2].map(|k| seen.iter().map(|c| c[k]).sum::<f32>() / n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 9;
    const BLUE: [u8; 3] = [40, 80, 180];
    const GREY: [u8; 3] = [120; 3];

    /// Looks straight ahead along z.
    fn camera() -> DepthCameraSpec {
        DepthCameraSpec {
            width: SIDE as i32,
            height: SIDE as i32,
            stride_px: 1,
            fx: 100.0,
            fy: 100.0,
            cx: 4.0,
            cy: 4.0,
            z_sign: 1.0,
            cam_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam_pos: [0.0; 3],
        }
    }

    fn picture(colour: [u8; 3], far_m: f32) -> (Vec<u8>, Vec<f32>) {
        (colour.repeat(SIDE * SIDE), vec![far_m; SIDE * SIDE])
    }

    #[test]
    fn the_arm_in_front_of_one_camera_does_not_colour_the_thing() {
        let cam = camera();
        let thing = [[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]];
        let (arm, near) = picture(GREY, 0.6);
        let (can, far) = picture(BLUE, 1.0);
        let is_blue = |c: Option<[f32; 3]>| c.is_some_and(|c| c[2] > 0.6 && c[0] < 0.2);
        let both = Sight::of([(&arm[..], &near[..], &cam), (&can[..], &far[..], &cam)].into_iter());
        assert!(is_blue(both.mean(&thing)));
        let blocked = Sight::of([(&arm[..], &near[..], &cam)].into_iter());
        assert_eq!(blocked.mean(&thing), None, "nobody sees its colour");
        let plain = Sight::plain(Some((&can[..], &cam)));
        assert!(is_blue(plain.mean(&thing)));
        assert!(Sight::plain(None).is_blind());
    }
}
