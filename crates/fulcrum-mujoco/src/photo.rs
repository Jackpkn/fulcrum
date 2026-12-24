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
