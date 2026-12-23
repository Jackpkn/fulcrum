//! What a real depth camera does to a perfect depth image: noise, missing pixels, a slightly wrong idea of
//! where the camera is, and pictures that arrive late.
//!
//! Corruption depends only on the seed, the camera and the capture time, so every run can be repeated.

use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec};
use nalgebra::{Matrix3, Rotation3, Vector3};
use std::collections::VecDeque;

const NEAR_M: f32 = 0.05;
const FAR_M: f32 = 3.5;
/// Depth step between neighbouring pixels that counts as an object edge.
const EDGE_STEP_M: f32 = 0.03;
/// Missing pixels come in patches of this size, and a patch lasts this long.
const PATCH_PX: usize = 6;
const PATCH_NS: u64 = 200_000_000;

/// Errors of a depth camera. The default is a perfect one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DepthSensor {
    /// Standard deviation of the range at any distance (m).
    pub noise_m: f32,
    /// Extra standard deviation per square metre of range: stereo error grows with distance squared.
    pub noise_per_m2: f32,
    /// Share of the image lost in random patches.
    pub hole_rate: f32,
    /// Chance to lose a pixel next to a depth edge.
    pub edge_loss: f32,
    /// Chance to lose a pixel on a see-through surface.
    pub clear_loss: f32,
    /// Fixed error of the believed camera pose, the same for all cameras (m, rad).
    pub pose_error: ([f64; 3], [f64; 3]),
    /// Age of the newest picture when it can be used. Zero: the scene is seen as it is now.
    pub delay_s: f64,
    /// Pictures per second while `delay_s` is not zero.
    pub rate_hz: f64,
    pub seed: u64,
}

/// Picture of the fixed cameras. The default is the small colourless one of the older tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraImage {
    pub width: i32,
    pub height: i32,
    pub colour: bool,
}

impl Default for CameraImage {
    fn default() -> Self {
        Self {
            width: 96,
            height: 72,
            colour: false,
        }
    }
}

/// Standard deviation of a colour channel (of 255).
const COLOUR_NOISE: f32 = 4.0;

/// Colour picture from lit surface colours (four values per pixel, the last is opacity).
pub(crate) fn colour_picture(rgba: &[f32], seed: u64) -> Vec<u8> {
    rgba.chunks_exact(4)
        .enumerate()
        .flat_map(|(i, c)| {
            [0, 1, 2].map(|k| (c[k] * 255.0 + COLOUR_NOISE * bell(seed, 3 * i + k)) as u8)
        })
        .collect()
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Uniform in 0..1 from a key.
fn chance(key: u64) -> f32 {
    (mix(key) >> 40) as f32 / (1u64 << 24) as f32
}

/// Roughly normal, unit variance after scaling by sqrt(2).
fn bell(seed_base: u64, pixel: usize) -> f32 {
    let mut s = (seed_base ^ (pixel as u64).wrapping_mul(0x9e37_79b9)) as u32;
    let mut sum = -3.0f32;
    for _ in 0..6 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        sum += (s >> 8) as f32 / (1u32 << 24) as f32;
    }
    sum * std::f32::consts::SQRT_2
}

/// Shift and turn a believed camera pose.
pub fn misplace(cam: &mut DepthCameraSpec, (shift, turn): ([f64; 3], [f64; 3])) {
    let r = Rotation3::new(Vector3::from(turn)).matrix()
        * Matrix3::from_row_slice(&cam.cam_rot.map(f64::from));
    for i in 0..3 {
        cam.cam_pos[i] += shift[i] as f32;
        for j in 0..3 {
            cam.cam_rot[3 * i + j] = r[(i, j)] as f32;
        }
    }
}

impl DepthSensor {
    /// Turn a perfect image into what the camera reports. `alpha` is the opacity seen by each pixel.
    pub fn corrupt(
        &self,
        depth: &mut [f32],
        alpha: &[f32],
        cam: &mut DepthCameraSpec,
        camera: usize,
        captured_ns: u64,
    ) {
        let seed = self.seed ^ captured_ns ^ ((camera as u64 + 1) << 40);
        let w = cam.width.max(1) as usize;
        let lost = self.lost_pixels(depth, alpha, w, camera, captured_ns, seed);
        for (i, d) in depth.iter_mut().enumerate() {
            if *d <= NEAR_M || *d >= FAR_M {
                continue;
            }
            let sigma = self.noise_m + self.noise_per_m2 * *d * *d;
            if sigma > 0.0 {
                *d = (*d + bell(seed, i) * sigma).max(0.06);
            }
        }
        for i in lost {
            depth[i] = 0.0;
        }
        if self.pose_error != ([0.0; 3], [0.0; 3]) {
            misplace(cam, self.pose_error);
        }
    }

    fn lost_pixels(
        &self,
        depth: &[f32],
        alpha: &[f32],
        w: usize,
        camera: usize,
        captured_ns: u64,
        seed: u64,
    ) -> Vec<usize> {
        if self.hole_rate <= 0.0 && self.edge_loss <= 0.0 && self.clear_loss <= 0.0 {
            return Vec::new();
        }
        let patch_seed = mix(self.seed ^ (captured_ns / PATCH_NS) ^ ((camera as u64 + 1) << 48));
        let at_edge = |i: usize| {
            let near = |j: usize| (depth[i] - depth[j]).abs() > EDGE_STEP_M;
            (i % w > 0 && near(i - 1))
                || (i % w + 1 < w && near(i + 1))
                || (i >= w && near(i - w))
                || (i + w < depth.len() && near(i + w))
        };
        (0..depth.len())
            .filter(|&i| {
                let patch = (i / w / PATCH_PX) << 20 | (i % w / PATCH_PX);
                let draw = |salt: u64| chance(seed ^ mix(i as u64 ^ (salt << 56)));
                chance(patch_seed ^ patch as u64) < self.hole_rate
                    || (alpha.get(i).is_some_and(|a| *a < 0.99) && draw(1) < self.clear_loss)
                    || (self.edge_loss > 0.0 && at_edge(i) && draw(2) < self.edge_loss)
            })
            .collect()
    }
}

/// One set of pictures with the robot's own shape at that moment.
#[derive(Clone)]
pub(crate) struct Capture {
    pub taken_ns: u64,
    pub frames: Vec<(Vec<f32>, DepthCameraSpec)>,
    pub robot: CapsuleSetSoA,
    /// The hand camera, if it was read.
    pub wrist: Option<(Vec<f32>, DepthCameraSpec)>,
    /// Colour pictures of the fixed cameras, or none.
    pub colours: Vec<Vec<u8>>,
}

/// Pictures on their way from the camera to the controller.
#[derive(Default)]
pub(crate) struct CameraStream {
    queue: VecDeque<Capture>,
}

impl CameraStream {
    pub fn push(&mut self, c: Capture) {
        self.queue.push_back(c);
    }

    /// Whether the next picture is due.
    pub fn due(&self, now_ns: u64, rate_hz: f64) -> bool {
        let gap = (1e9 / rate_hz.max(1.0)) as u64;
        self.queue.back().is_none_or(|c| now_ns >= c.taken_ns + gap)
    }

    /// Forget pictures that a newer delivered one has replaced.
    pub fn trim(&mut self, now_ns: u64, delay_ns: u64) {
        while self.queue.len() > 1 && self.queue[1].taken_ns + delay_ns <= now_ns {
            self.queue.pop_front();
        }
    }

    /// Newest picture that has arrived; the very first one is used even if early.
    pub fn delivered(&self, now_ns: u64, delay_ns: u64) -> Option<&Capture> {
        self.queue
            .iter()
            .rev()
            .find(|c| c.taken_ns + delay_ns <= now_ns)
            .or_else(|| self.queue.front())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam(w: i32, h: i32) -> DepthCameraSpec {
        DepthCameraSpec {
            width: w,
            height: h,
            stride_px: 1,
            fx: 80.0,
            fy: 80.0,
            cx: 0.5 * w as f32,
            cy: 0.5 * h as f32,
            z_sign: -1.0,
            cam_rot: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            cam_pos: [0.0; 3],
        }
    }

    fn view(s: &DepthSensor, scene: &[f32], alpha: &[f32], t: u64) -> Vec<f32> {
        let mut d = scene.to_vec();
        s.corrupt(&mut d, alpha, &mut cam(60, 40), 0, t);
        d
    }

    fn lost(d: &[f32]) -> f32 {
        d.iter().filter(|v| **v == 0.0).count() as f32 / d.len() as f32
    }

    #[test]
    fn a_perfect_sensor_changes_nothing() {
        let scene = vec![1.0; 2400];
        assert_eq!(view(&DepthSensor::default(), &scene, &[], 5), scene);
    }

    #[test]
    fn noise_has_the_asked_size_and_grows_with_distance() {
        let s = DepthSensor {
            noise_m: 0.002,
            noise_per_m2: 0.003,
            ..Default::default()
        };
        let sigma = |z: f32| {
            let d = view(&s, &vec![z; 2400], &[], 7);
            (d.iter().map(|v| (v - z).powi(2)).sum::<f32>() / d.len() as f32).sqrt()
        };
        assert!((sigma(1.0) - 0.005).abs() < 0.0007, "{}", sigma(1.0));
        assert!((sigma(2.0) - 0.014).abs() < 0.0015, "{}", sigma(2.0));
    }

    #[test]
    fn pixels_are_lost_in_patches_at_edges_and_on_clear_surfaces() {
        let flat = vec![1.0; 2400];
        let holes = DepthSensor {
            hole_rate: 0.1,
            ..Default::default()
        };
        let mean = (0..20)
            .map(|k| lost(&view(&holes, &flat, &[], k * PATCH_NS)))
            .sum::<f32>()
            / 20.0;
        assert!((mean - 0.1).abs() < 0.03, "{mean}");

        let step: Vec<f32> = (0..2400)
            .map(|i| if i % 60 < 30 { 1.0 } else { 1.2 })
            .collect();
        let edges = DepthSensor {
            edge_loss: 1.0,
            ..Default::default()
        };
        let d = view(&edges, &step, &[], 3);
        assert!((0..2400).all(|i| (d[i] == 0.0) == matches!(i % 60, 29 | 30)));

        let clear = DepthSensor {
            clear_loss: 0.7,
            ..Default::default()
        };
        let alpha: Vec<f32> = (0..2400)
            .map(|i| if i < 1200 { 0.3 } else { 1.0 })
            .collect();
        let d = view(&clear, &flat, &alpha, 3);
        assert!((lost(&d[..1200]) - 0.7).abs() < 0.05 && lost(&d[1200..]) == 0.0);
    }

    #[test]
    fn the_same_moment_looks_the_same_and_the_next_one_does_not() {
        let s = DepthSensor {
            noise_m: 0.002,
            hole_rate: 0.05,
            seed: 4,
            ..Default::default()
        };
        let scene = vec![1.0; 2400];
        assert_eq!(view(&s, &scene, &[], 9), view(&s, &scene, &[], 9));
        assert_ne!(view(&s, &scene, &[], 9), view(&s, &scene, &[], 10));
    }

    #[test]
    fn a_wrong_pose_moves_what_is_believed_not_what_is_measured() {
        let s = DepthSensor {
            pose_error: ([0.01, 0.0, 0.0], [0.0, 0.0, 0.02]),
            ..Default::default()
        };
        let (mut d, mut c) = (vec![1.0f32; 2400], cam(60, 40));
        s.corrupt(&mut d, &[], &mut c, 0, 1);
        assert!(d.iter().all(|v| *v == 1.0));
        assert!((c.cam_pos[0] - 0.01).abs() < 1e-6 && (c.cam_rot[3] - 0.02).abs() < 1e-4);
    }

    #[test]
    fn pictures_arrive_late_and_old_ones_are_dropped() {
        let shot = |t| Capture {
            taken_ns: t,
            frames: Vec::new(),
            robot: CapsuleSetSoA::default(),
            wrist: None,
            colours: Vec::new(),
        };
        let mut s = CameraStream::default();
        assert!(s.due(0, 10.0) && s.delivered(0, 50).is_none());
        for t in [0, 100, 200, 300] {
            s.push(shot(t));
        }
        assert_eq!(s.delivered(10, 50).unwrap().taken_ns, 0);
        assert_eq!(s.delivered(260, 50).unwrap().taken_ns, 200);
        s.trim(260, 50);
        assert_eq!(s.queue.len(), 2);
        assert!(!s.due(1_000, 10.0) && s.due(100_000_300, 10.0));
    }
}
