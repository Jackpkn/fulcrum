//! A colour picture from a fixed camera, for a reader of pictures such as a vision-language model.

use crate::backend::MujocoBackend;
use fulcrum_simd::DepthCameraSpec;

/// Points closer to the lens than this are not in the picture.
const NEAR_M: f32 = 0.04;

#[derive(Clone, Debug)]
pub struct Photo {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub camera: DepthCameraSpec,
}

impl Photo {
    /// Pixel (from the left, from the top) at which a point of the world appears.
    pub fn pixel_of(&self, p: [f32; 3]) -> Option<[i32; 2]> {
        let c = &self.camera;
        let d = [0, 1, 2].map(|i| p[i] - c.cam_pos[i]);
        let along = |axis: usize| (0..3).map(|i| c.cam_rot[3 * i + axis] * d[i]).sum::<f32>();
        let depth = -along(2);
        if depth <= NEAR_M {
            return None;
        }
        let px = [
            (c.cx + c.fx * along(0) / depth).round() as i32,
            (c.cy - c.fy * along(1) / depth).round() as i32,
        ];
        let inside =
            (0..self.width as i32).contains(&px[0]) && (0..self.height as i32).contains(&px[1]);
        inside.then_some(px)
    }

    /// Place on the table (height zero) that a pixel shows if nothing stands in between.
    pub fn table_at(&self, pixel: [f32; 2]) -> Option<[f32; 2]> {
        let c = &self.camera;
        let ray = [
            (pixel[0] - c.cx) / c.fx,
            -(pixel[1] - c.cy) / c.fy,
            -1.0_f32,
        ];
        let world = [0, 1, 2].map(|i| (0..3).map(|k| c.cam_rot[3 * i + k] * ray[k]).sum::<f32>());
        if world[2] > -1e-3 {
            return None;
        }
        let t = -c.cam_pos[2] / world[2];
        Some([c.cam_pos[0] + t * world[0], c.cam_pos[1] + t * world[1]])
    }
}

/// Shading may change the brightness this much within one thing, and its hue this much.
const DARKER: f32 = 0.45;
const HUE_TOL: f32 = 0.05;

/// Brightness, and the shares of red, green and blue in it.
fn tone(rgb: &[u8]) -> (f32, [f32; 3]) {
    let c = [0, 1, 2].map(|i| f32::from(rgb[i]) + 1.0);
    let sum: f32 = c.iter().sum();
    (sum, c.map(|v| v / sum))
}

impl Photo {
    /// The connected pixels that have the colour of the thing at `pixel`, as a mask over the picture.
    pub fn region(&self, pixel: [f32; 2]) -> Vec<bool> {
        let (w, h) = (self.width, self.height);
        let mut mask = vec![false; w * h];
        let [u, v] = pixel.map(|p| p as usize);
        if u >= w || v >= h {
            return mask;
        }
        let tone_at = |i: usize| tone(&self.rgb[3 * i..3 * i + 3]);
        let (light, hue) = tone_at(v * w + u);
        let alike = |i: usize| {
            let (l, c) = tone_at(i);
            let ratio = l.min(light) / l.max(light);
            ratio > DARKER && (0..3).all(|k| (c[k] - hue[k]).abs() < HUE_TOL)
        };
        let mut open = vec![v * w + u];
        mask[v * w + u] = true;
        while let Some(i) = open.pop() {
            let (x, y) = (i % w, i / w);
            let beside = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then_some(i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then_some(i + w),
            ];
            for n in beside.into_iter().flatten() {
                if !mask[n] && alike(n) {
                    mask[n] = true;
                    open.push(n);
                }
            }
        }
        mask
    }

    /// Mean colour under a mask, 0 to 1.
    pub fn colour_of(&self, mask: &[bool]) -> [f32; 3] {
        let (mut sum, mut n) = ([0.0f32; 3], 0.0f32);
        for (c, _) in self.rgb.chunks_exact(3).zip(mask).filter(|(_, m)| **m) {
            n += 255.0;
            for k in 0..3 {
                sum[k] += f32::from(c[k]);
            }
        }
        sum.map(|s| s / n.max(1.0))
    }

    /// How far a point lies in front of the lens (m).
    pub fn depth_of(&self, p: [f32; 3]) -> f32 {
        let c = &self.camera;
        -(0..3)
            .map(|i| c.cam_rot[3 * i + 2] * (p[i] - c.cam_pos[i]))
            .sum::<f32>()
    }
}

impl MujocoBackend {
    pub fn photo(&self, camera: &str, width: usize, height: usize) -> Result<Photo, String> {
        let mut rgba = vec![0.0f32; 4 * width * height];
        let (_, spec) = self
            .raycast(camera, width as i32, height as i32, &mut rgba)
            .ok_or_else(|| format!("no picture from camera {camera}"))?;
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let rgb = rgba
            .chunks_exact(4)
            .flat_map(|p| [byte(p[0]), byte(p[1]), byte(p[2])])
            .collect();
        Ok(Photo {
            width,
            height,
            rgb,
            camera: spec,
        })
    }
}
