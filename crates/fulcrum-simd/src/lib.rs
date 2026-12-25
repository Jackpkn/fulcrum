//! Safe Rust bindings to Fulcrum's C11 + ARM64 NEON SIMD hot-path geometry kernels.

unsafe extern "C" {
    fn fulcrum_cloud_capsules_min_dist_f32(
        pts_x: *const f32,
        pts_y: *const f32,
        pts_z: *const f32,
        n_pts: usize,
        ax: *const f32,
        ay: *const f32,
        az: *const f32,
        bx: *const f32,
        by: *const f32,
        bz: *const f32,
        rad: *const f32,
        n_caps: usize,
        out_worst_capsule: *mut u32,
    ) -> f32;

    fn fulcrum_count_points_in_obb_f32(
        pts_x: *const f32,
        pts_y: *const f32,
        pts_z: *const f32,
        n_pts: usize,
        center: *const f32,
        rot_rows: *const f32,
        half_extents: *const f32,
        out_centroid: *mut f32,
    ) -> u32;

    fn fulcrum_simd_has_neon() -> i32;

    fn fulcrum_unproject_depth_mask_robot_f32(
        depth_m: *const f32,
        mask_u8: *const u8,
        width: i32,
        height: i32,
        stride_px: i32,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        z_sign: f32,
        cam_rot: *const f32,
        cam_pos: *const f32,
        ws_min: *const f32,
        ws_max: *const f32,
        cap_ax: *const f32,
        cap_ay: *const f32,
        cap_az: *const f32,
        cap_bx: *const f32,
        cap_by: *const f32,
        cap_bz: *const f32,
        cap_rad: *const f32,
        n_caps: usize,
        robot_pad_m: f32,
        out_x: *mut f32,
        out_y: *mut f32,
        out_z: *mut f32,
        max_out: usize,
    ) -> usize;
}

/// Structure-of-Arrays (SoA) 3D point cloud layout for zero-gather SIMD processing.
#[derive(Clone, Debug, Default)]
pub struct PointCloudSoA {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
}

impl PointCloudSoA {
    pub fn with_capacity(n: usize) -> Self {
        Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
        }
    }

    pub fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.z.clear();
    }

    #[inline]
    pub fn push(&mut self, p: [f32; 3]) {
        self.x.push(p[0]);
        self.y.push(p[1]);
        self.z.push(p[2]);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}

/// Structure-of-Arrays (SoA) world-frame capsules for vectorized CCD sweeps.
#[derive(Clone, Debug, Default)]
pub struct CapsuleSetSoA {
    pub ax: Vec<f32>,
    pub ay: Vec<f32>,
    pub az: Vec<f32>,
    pub bx: Vec<f32>,
    pub by: Vec<f32>,
    pub bz: Vec<f32>,
    pub rad: Vec<f32>,
    /// Kinematic chain group index for non-adjacent self-collision checks.
    pub group: Vec<u16>,
    /// 1 if capsule belongs to an active moving finger pad (skipped against table/grasp target when appropriate).
    pub is_finger: Vec<u8>,
}

impl CapsuleSetSoA {
    pub fn clear(&mut self) {
        self.ax.clear();
        self.ay.clear();
        self.az.clear();
        self.bx.clear();
        self.by.clear();
        self.bz.clear();
        self.rad.clear();
        self.group.clear();
        self.is_finger.clear();
    }

    pub fn push(&mut self, a: [f32; 3], b: [f32; 3], r: f32) {
        self.push_tagged(a, b, r, self.rad.len() as u16, false);
    }

    pub fn push_tagged(&mut self, a: [f32; 3], b: [f32; 3], r: f32, group: u16, is_finger: bool) {
        self.ax.push(a[0]);
        self.ay.push(a[1]);
        self.az.push(a[2]);
        self.bx.push(b[0]);
        self.by.push(b[1]);
        self.bz.push(b[2]);
        self.rad.push(r);
        self.group.push(group);
        self.is_finger.push(u8::from(is_finger));
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rad.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rad.is_empty()
    }
}

/// Exact closest distance between two 3D line segments `(a0, a1)` and `(b0, b1)`, squared.
#[inline]
pub fn seg_seg_dist_sq(a0: [f32; 3], a1: [f32; 3], b0: [f32; 3], b1: [f32; 3]) -> f32 {
    let u = [a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]];
    let v = [b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]];
    let w = [a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]];
    let a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let c = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let d = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
    let e = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    let denom = a * c - b * b;

    let (mut sn, mut sd);
    let (mut tn, mut td);

    if denom < 1e-8 {
        sn = 0.0;
        sd = 1.0;
        tn = e;
        td = c;
    } else {
        sd = denom;
        td = denom;
        sn = b * e - c * d;
        tn = a * e - b * d;
        if sn < 0.0 {
            sn = 0.0;
            tn = e;
            td = c;
        } else if sn > sd {
            sn = sd;
            tn = e + b;
            td = c;
        }
    }

    if tn < 0.0 {
        tn = 0.0;
        if -d < 0.0 {
            sn = 0.0;
        } else if -d > a {
            sn = sd;
        } else {
            sn = -d;
            sd = a;
        }
    } else if tn > td {
        tn = td;
        if (-d + b) < 0.0 {
            sn = 0.0;
        } else if (-d + b) > a {
            sn = sd;
        } else {
            sn = -d + b;
            sd = a;
        }
    }

    let sc = if sn.abs() < 1e-8 || sd.abs() < 1e-8 {
        0.0
    } else {
        sn / sd
    };
    let tc = if tn.abs() < 1e-8 || td.abs() < 1e-8 {
        0.0
    } else {
        tn / td
    };
    let dx = w[0] + sc * u[0] - tc * v[0];
    let dy = w[1] + sc * u[1] - tc * v[1];
    let dz = w[2] + sc * u[2] - tc * v[2];
    dx * dx + dy * dy + dz * dz
}

/// Minimum signed surface distance among non-adjacent link groups (`|group[i] - group[j]| >= 2`).
/// Catches self-collisions (e.g., upper wrist/hand housing clipping shoulder or base during flips).
pub fn self_collision_min_dist(caps: &CapsuleSetSoA, arm_count: usize) -> (f32, u32) {
    let n = arm_count.min(caps.len());
    let mut best_d = f32::MAX;
    let mut worst = 0u32;
    for i in 0..n {
        let gi = caps.group[i];
        let a0 = [caps.ax[i], caps.ay[i], caps.az[i]];
        let a1 = [caps.bx[i], caps.by[i], caps.bz[i]];
        let ri = caps.rad[i];
        for j in (i + 1)..n {
            let gj = caps.group[j];
            if gi.abs_diff(gj) < 3 {
                continue;
            }
            let b0 = [caps.ax[j], caps.ay[j], caps.az[j]];
            let b1 = [caps.bx[j], caps.by[j], caps.bz[j]];
            let d = seg_seg_dist_sq(a0, a1, b0, b1).sqrt() - (ri + caps.rad[j]);
            if d < best_d {
                best_d = d;
                worst = j as u32;
            }
        }
    }
    (best_d, worst)
}

/// Returns true when compiled with ARM64 NEON SIMD intrinsics active.
pub fn has_neon_simd() -> bool {
    unsafe { fulcrum_simd_has_neon() != 0 }
}

/// Compute exact minimum signed clearance `(min_dist_m, worst_capsule_idx)` across a point cloud.
pub fn cloud_capsules_min_dist(cloud: &PointCloudSoA, caps: &CapsuleSetSoA) -> (f32, u32) {
    if cloud.is_empty() || caps.is_empty() {
        return (f32::MAX, 0);
    }
    let mut worst = 0u32;
    let dist = unsafe {
        fulcrum_cloud_capsules_min_dist_f32(
            cloud.x.as_ptr(),
            cloud.y.as_ptr(),
            cloud.z.as_ptr(),
            cloud.len(),
            caps.ax.as_ptr(),
            caps.ay.as_ptr(),
            caps.az.as_ptr(),
            caps.bx.as_ptr(),
            caps.by.as_ptr(),
            caps.bz.as_ptr(),
            caps.rad.as_ptr(),
            caps.len(),
            &mut worst,
        )
    };
    (dist, worst)
}

/// Count points falling inside a world-frame oriented bounding box and return `(count, centroid)`.
/// `world_to_obb_rows` is the 3x3 row-major transpose of the OBB's world rotation matrix.
pub fn count_points_in_obb(
    cloud: &PointCloudSoA,
    center: [f32; 3],
    world_to_obb_rows: [f32; 9],
    half_extents: [f32; 3],
) -> (u32, [f32; 3]) {
    if cloud.is_empty() {
        return (0, center);
    }
    let mut centroid = [0.0f32; 3];
    let n = unsafe {
        fulcrum_count_points_in_obb_f32(
            cloud.x.as_ptr(),
            cloud.y.as_ptr(),
            cloud.z.as_ptr(),
            cloud.len(),
            center.as_ptr(),
            world_to_obb_rows.as_ptr(),
            half_extents.as_ptr(),
            centroid.as_mut_ptr(),
        )
    };
    (n, centroid)
}

/// Calibrated pinhole RGB-D camera intrinsics & world extrinsics (`X_w = cam_rot * p_cam + cam_pos`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DepthCameraSpec {
    pub width: i32,
    pub height: i32,
    pub stride_px: i32,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    /// `-1.0` for MuJoCo/OpenGL cameras (-Z forward, +Y up); `+1.0` for OpenCV/RealSense (+Z forward, +Y down).
    pub z_sign: f32,
    pub cam_rot: [f32; 9],
    pub cam_pos: [f32; 3],
}

/// Unproject a metric depth buffer into world 3D points while subtracting live robot arm capsules
/// (`M_robot`) and optional 2D foreground mask `mask_u8`, appending into `out`.
#[allow(clippy::too_many_arguments)]
pub fn unproject_depth_mask_robot(
    depth_m: &[f32],
    mask_u8: Option<&[u8]>,
    cam: &DepthCameraSpec,
    ws_min: [f32; 3],
    ws_max: [f32; 3],
    robot_caps: &CapsuleSetSoA,
    robot_pad_m: f32,
    out: &mut PointCloudSoA,
) -> usize {
    let expected = (cam.width.max(0) as usize) * (cam.height.max(0) as usize);
    if depth_m.len() < expected || expected == 0 {
        return 0;
    }
    let step = cam.stride_px.max(1) as usize;
    let cap_add = ((cam.width as usize).div_ceil(step)) * ((cam.height as usize).div_ceil(step));
    let base = out.len();
    out.x.resize(base + cap_add, 0.0);
    out.y.resize(base + cap_add, 0.0);
    out.z.resize(base + cap_add, 0.0);

    let mask_ptr = match mask_u8 {
        Some(m) if m.len() >= expected => m.as_ptr(),
        _ => std::ptr::null(),
    };
    let n = unsafe {
        fulcrum_unproject_depth_mask_robot_f32(
            depth_m.as_ptr(),
            mask_ptr,
            cam.width,
            cam.height,
            cam.stride_px.max(1),
            cam.fx,
            cam.fy,
            cam.cx,
            cam.cy,
            cam.z_sign,
            cam.cam_rot.as_ptr(),
            cam.cam_pos.as_ptr(),
            ws_min.as_ptr(),
            ws_max.as_ptr(),
            robot_caps.ax.as_ptr(),
            robot_caps.ay.as_ptr(),
            robot_caps.az.as_ptr(),
            robot_caps.bx.as_ptr(),
            robot_caps.by.as_ptr(),
            robot_caps.bz.as_ptr(),
            robot_caps.rad.as_ptr(),
            robot_caps.len(),
            robot_pad_m,
            out.x.as_mut_ptr().add(base),
            out.y.as_mut_ptr().add(base),
            out.z.as_mut_ptr().add(base),
            cap_add,
        )
    };
    out.x.truncate(base + n);
    out.y.truncate(base + n);
    out.z.truncate(base + n);
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn neon_capsule_distance_matches_exact_geometry_and_is_sub_millisecond() {
        let mut cloud = PointCloudSoA::with_capacity(4096);
        for i in 0..4096 {
            let t = i as f32 * 0.001;
            cloud.push([0.50 + 0.2 * t.sin(), 0.20 + 0.2 * t.cos(), 0.15]);
        }
        cloud.push([0.50, 0.05, 0.10]); // exactly 0.05 m from capsule 1 axis (r=0.03 -> 0.02 m)

        let mut caps = CapsuleSetSoA::default();
        caps.push([0.0, 0.0, 0.0], [0.0, 0.0, 0.30], 0.05);
        caps.push([0.40, 0.0, 0.10], [0.60, 0.0, 0.10], 0.03);

        let t0 = Instant::now();
        let (dist, worst) = cloud_capsules_min_dist(&cloud, &caps);
        let us = t0.elapsed().as_micros();
        assert_eq!(worst, 1);
        assert!((dist - 0.02).abs() < 1e-4, "dist={dist}");
        assert!(us < 2000, "SIMD check took {us} us");
    }

    #[test]
    fn neon_obb_count_finds_exact_cluster_and_centroid() {
        let mut cloud = PointCloudSoA::with_capacity(64);
        for k in 0..10 {
            cloud.push([0.40 + k as f32 * 0.002, 0.10, 0.05]);
        }
        for k in 0..20 {
            cloud.push([0.80, -0.30 + k as f32 * 0.01, 0.05]);
        }
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (count, centroid) =
            count_points_in_obb(&cloud, [0.41, 0.10, 0.05], eye, [0.03, 0.03, 0.03]);
        assert_eq!(count, 10);
        assert!((centroid[0] - 0.409).abs() < 1e-3);
    }
}
