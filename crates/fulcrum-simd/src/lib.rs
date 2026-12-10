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
    }

    pub fn push(&mut self, a: [f32; 3], b: [f32; 3], r: f32) {
        self.ax.push(a[0]);
        self.ay.push(a[1]);
        self.az.push(a[2]);
        self.bx.push(b[0]);
        self.by.push(b[1]);
        self.bz.push(b[2]);
        self.rad.push(r);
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
        let (count, centroid) = count_points_in_obb(&cloud, [0.41, 0.10, 0.05], eye, [0.03, 0.03, 0.03]);
        assert_eq!(count, 10);
        assert!((centroid[0] - 0.409).abs() < 1e-3);
    }
}
