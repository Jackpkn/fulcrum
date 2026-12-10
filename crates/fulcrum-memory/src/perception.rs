//! Real RGB-D Perception Service (`Phi`) — zero simulator ground-truth peeking.
//!
//! Converts calibrated metric depth frames (+ optional 2D masks from SAM/VLM) into:
//!   1. Robot-free fused world-frame point clouds (`X_c(u) = R_c * p_cam(u) + t_c`, `M_robot` subtracted).
//!   2. Auto-estimated support plane `table_z` (zero hardcoded table height).
//!   3. Oriented 3D foreground clusters (`ObservedCluster`: centroid, PCA yaw quat, half-extents).
//!
//! Identical native Rust/C11 code runs on headless MuJoCo `mj_multiRay`, LIBERO `agentview` depth,
//! and real Intel RealSense / ZED cameras — also exported via C-ABI (`libfulcrum_memory.dylib`).

use crate::ObservedCluster;
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA, unproject_depth_mask_robot};
use std::collections::{HashMap, VecDeque};

/// Tuning parameters derived from sensor spacing (zero hardcoded scene geometry).
#[derive(Clone, Copy, Debug)]
pub struct DepthPerceptionConfig {
    pub ws_min: [f32; 3],
    pub ws_max: [f32; 3],
    pub robot_pad_m: f32,
    pub voxel_size_m: f32,
    pub table_margin_m: f32,
    pub min_cluster_pts: u32,
}

impl Default for DepthPerceptionConfig {
    fn default() -> Self {
        Self {
            ws_min: [0.16, -0.45, -0.04],
            ws_max: [0.85, 0.45, 0.50],
            robot_pad_m: 0.018,
            voxel_size_m: 0.014,
            table_margin_m: 0.008,
            min_cluster_pts: 8,
        }
    }
}

/// Estimate the dominant horizontal support plane `table_z` via a fine z-histogram peak.
pub fn estimate_table_z(cloud: &PointCloudSoA, bin_size_m: f32) -> Option<f32> {
    if cloud.len() < 16 {
        return None;
    }
    let bin = bin_size_m.max(0.004);
    let mut hist: HashMap<i32, u32> = HashMap::new();
    for &z in &cloud.z {
        let b = (z / bin).floor() as i32;
        *hist.entry(b).or_insert(0) += 1;
    }
    // Find the lowest strong peak (table sits below tabletop objects).
    let max_cnt = *hist.values().max().unwrap_or(&0);
    if max_cnt < 12 {
        return None;
    }
    let threshold = (max_cnt / 3).max(12);
    let mut best_bin: Option<i32> = None;
    for (&b, &cnt) in &hist {
        if cnt >= threshold && best_bin.is_none_or(|cur| b < cur) {
            best_bin = Some(b);
        }
    }
    let b = best_bin?;
    let lo = b as f32 * bin;
    let hi = lo + bin;
    let mut sum = 0.0f64;
    let mut n = 0u32;
    for &z in &cloud.z {
        if z >= lo - bin * 0.5 && z <= hi + bin * 0.5 {
            sum += z as f64;
            n += 1;
        }
    }
    if n > 0 { Some((sum / n as f64) as f32) } else { Some(lo + 0.5 * bin) }
}

/// Fit an oriented 3D bounding box (centroid, 2D PCA yaw quaternion, half-extents) to `pts`.
/// Applies physically grounded tabletop completion down to `table_z` when single-view depth
/// only sees an object's top/side surfaces.
pub fn fit_oriented_cluster(
    pts: &[[f32; 3]],
    table_z: f32,
) -> Option<ObservedCluster> {
    if pts.len() < 4 {
        return None;
    }
    let n = pts.len() as f64;
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    let mut z_min = f32::MAX;
    let mut z_max = f32::MIN;
    for p in pts {
        mx += p[0] as f64;
        my += p[1] as f64;
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
    }
    mx /= n;
    my /= n;

    // 2D XY covariance PCA recovers object principal yaw angle without any ground-truth pose!
    let mut cxx = 0.0f64;
    let mut cxy = 0.0f64;
    let mut cyy = 0.0f64;
    for p in pts {
        let dx = p[0] as f64 - mx;
        let dy = p[1] as f64 - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    let diff = cxx - cyy;
    let yaw = if (diff * diff + 4.0 * cxy * cxy).sqrt() > 1e-6 * n {
        0.5 * (2.0 * cxy).atan2(diff)
    } else {
        0.0
    };
    let (sy, cy) = yaw.sin_cos();

    let mut u_min = f64::MAX;
    let mut u_max = f64::MIN;
    let mut v_min = f64::MAX;
    let mut v_max = f64::MIN;
    for p in pts {
        let dx = p[0] as f64 - mx;
        let dy = p[1] as f64 - my;
        let u = dx * cy + dy * sy;
        let v = -dx * sy + dy * cy;
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    let u_mid = 0.5 * (u_min + u_max);
    let v_mid = 0.5 * (v_min + v_max);
    let cx = mx + u_mid * cy - v_mid * sy;
    let cy_w = my + u_mid * sy + v_mid * cy;

    // Tabletop depth completion: overhead/front depth cannot observe occluded undersides resting on the table.
    let base_z = if (z_min - table_z) < 0.055 {
        table_z
    } else {
        z_min
    };
    let cz = 0.5 * (base_z + z_max);
    let hx = (0.5 * (u_max - u_min) as f32).max(0.006);
    let hy = (0.5 * (v_max - v_min) as f32).max(0.006);
    let hz = (0.5 * (z_max - base_z)).max(0.006);

    let half_yaw = 0.5 * yaw;
    let quat = [half_yaw.cos() as f32, 0.0, 0.0, half_yaw.sin() as f32];
    Some(ObservedCluster {
        centroid: [cx as f32, cy_w as f32, cz],
        half_extents: [hx, hy, hz],
        quat: Some(quat),
        point_count: pts.len() as u32,
    })
}

/// Extract disconnected 3D foreground object clusters above `table_z` via fast 26-neighbor voxel BFS.
pub fn extract_foreground_clusters(
    cloud: &PointCloudSoA,
    table_z: f32,
    cfg: &DepthPerceptionConfig,
) -> Vec<ObservedCluster> {
    let cell = (cfg.voxel_size_m * 1.45).max(0.012);
    let inv_cell = 1.0 / cell;
    let z_cut = table_z + cfg.table_margin_m.max(0.006);

    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for i in 0..cloud.len() {
        let z = cloud.z[i];
        if z < z_cut {
            continue;
        }
        let key = (
            (cloud.x[i] * inv_cell).floor() as i32,
            (cloud.y[i] * inv_cell).floor() as i32,
            (z * inv_cell).floor() as i32,
        );
        grid.entry(key).or_default().push(i);
    }

    let mut visited: HashMap<(i32, i32, i32), bool> = HashMap::with_capacity(grid.len());
    let mut clusters = Vec::new();
    let mut queue = VecDeque::new();
    let mut comp_pts: Vec<[f32; 3]> = Vec::new();

    for &start_key in grid.keys() {
        if visited.contains_key(&start_key) {
            continue;
        }
        visited.insert(start_key, true);
        queue.push_back(start_key);
        comp_pts.clear();

        while let Some(k) = queue.pop_front() {
            if let Some(indices) = grid.get(&k) {
                for &idx in indices {
                    comp_pts.push([cloud.x[idx], cloud.y[idx], cloud.z[idx]]);
                }
            }
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let nb = (k.0 + dx, k.1 + dy, k.2 + dz);
                        if grid.contains_key(&nb) && !visited.contains_key(&nb) {
                            visited.insert(nb, true);
                            queue.push_back(nb);
                        }
                    }
                }
            }
        }

        if comp_pts.len() < cfg.min_cluster_pts as usize {
            continue;
        }
        if let Some(cl) = fit_oriented_cluster(&comp_pts, table_z) {
            // Reject background walls/fixtures wider than 45 cm across a single axis.
            if cl.half_extents[0] < 0.24 && cl.half_extents[1] < 0.24 && cl.half_extents[2] < 0.24 {
                clusters.push(cl);
            }
        }
    }

    // Deterministic ordering by (x, y) for stable cross-frame inspection.
    clusters.sort_by(|a, b| {
        a.centroid[0]
            .total_cmp(&b.centroid[0])
            .then_with(|| a.centroid[1].total_cmp(&b.centroid[1]))
    });
    clusters
}

/// Complete multi-view RGB-D perception pipeline: fuses calibrated depth frames, subtracts live
/// robot arm capsules, estimates `table_z`, and returns foreground 3D clusters + clean point cloud.
pub fn perceive_from_depth_frames(
    frames: &[(&[f32], Option<&[u8]>, DepthCameraSpec)],
    robot_caps: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
    cloud_out: &mut PointCloudSoA,
) -> (f32, Vec<ObservedCluster>) {
    cloud_out.clear();
    for (depth, mask, cam) in frames {
        unproject_depth_mask_robot(
            depth,
            *mask,
            cam,
            cfg.ws_min,
            cfg.ws_max,
            robot_caps,
            cfg.robot_pad_m,
            cloud_out,
        );
    }
    let table_z = estimate_table_z(cloud_out, 0.008).unwrap_or(0.0);
    let clusters = extract_foreground_clusters(cloud_out, table_z, cfg);
    // Strip flat table-plane points from `cloud_out` now that `table_z` is extracted analytically:
    // keeps `SparseEsdf` compact and ensures NEON `count_points_in_obb` never mistakes bare table
    // pixels for an object that a human moved away!
    let z_cut = table_z + cfg.table_margin_m.max(0.006);
    let mut write = 0usize;
    for read in 0..cloud_out.len() {
        if cloud_out.z[read] >= z_cut {
            cloud_out.x[write] = cloud_out.x[read];
            cloud_out.y[write] = cloud_out.y[read];
            cloud_out.z[write] = cloud_out.z[read];
            write += 1;
        }
    }
    cloud_out.x.truncate(write);
    cloud_out.y.truncate(write);
    cloud_out.z.truncate(write);
    (table_z, clusters)
}

/// Mask-guided 3D localization (Robota-RSI Eq. 8): given a 2D semantic mask (e.g. from SAM / VLM)
/// over one or more cameras, unprojects only masked non-robot pixels and returns the fused 3D OBB.
pub fn localize_from_masks(
    frames: &[(&[f32], &[u8], DepthCameraSpec)],
    robot_caps: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
    table_z: f32,
) -> Option<ObservedCluster> {
    let mut cloud = PointCloudSoA::default();
    for (depth, mask, cam) in frames {
        unproject_depth_mask_robot(
            depth,
            Some(mask),
            cam,
            cfg.ws_min,
            cfg.ws_max,
            robot_caps,
            cfg.robot_pad_m,
            &mut cloud,
        );
    }
    let mut pts = Vec::with_capacity(cloud.len());
    let z_cut = table_z + cfg.table_margin_m * 0.5;
    for i in 0..cloud.len() {
        if cloud.z[i] >= z_cut {
            pts.push([cloud.x[i], cloud.y[i], cloud.z[i]]);
        }
    }
    fit_oriented_cluster(&pts, table_z)
}

/// C-ABI result struct for Python / external platform adapters (LIBERO, RealSense, ZED).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RgbdClusterC {
    pub centroid: [f32; 3],
    pub half_extents: [f32; 3],
    pub quat_world: [f32; 4],
    pub point_count: u32,
    pub _pad: u32,
}

/// C-ABI entry point: process a single calibrated metric depth frame (+ optional 2D mask)
/// directly in native Rust + C11/NEON and return discovered 3D oriented clusters + `table_z`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fulcrum_rgbd_extract_clusters(
    depth_m: *const f32,
    mask_u8: *const u8,
    cam: *const DepthCameraSpec,
    ws_min: *const f32,
    ws_max: *const f32,
    voxel_size_m: f32,
    out_table_z: *mut f32,
    out_clusters: *mut RgbdClusterC,
    max_clusters: u32,
) -> i32 {
    if depth_m.is_null() || cam.is_null() || out_clusters.is_null() {
        return -1;
    }
    let cam_spec = unsafe { *cam };
    let n_px = (cam_spec.width.max(0) as usize) * (cam_spec.height.max(0) as usize);
    if n_px == 0 {
        return 0;
    }
    let depth_slice = unsafe { std::slice::from_raw_parts(depth_m, n_px) };
    let mask_slice = if mask_u8.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask_u8, n_px) })
    };
    let mut cfg = DepthPerceptionConfig::default();
    if !ws_min.is_null() && !ws_max.is_null() {
        let mn = unsafe { std::slice::from_raw_parts(ws_min, 3) };
        let mx = unsafe { std::slice::from_raw_parts(ws_max, 3) };
        cfg.ws_min = [mn[0], mn[1], mn[2]];
        cfg.ws_max = [mx[0], mx[1], mx[2]];
    }
    if voxel_size_m > 0.002 {
        cfg.voxel_size_m = voxel_size_m;
    }
    let empty_caps = CapsuleSetSoA::default();
    let mut cloud = PointCloudSoA::default();
    let (tz, clusters) = perceive_from_depth_frames(
        &[(depth_slice, mask_slice, cam_spec)],
        &empty_caps,
        &cfg,
        &mut cloud,
    );
    if !out_table_z.is_null() {
        unsafe {
            *out_table_z = tz;
        }
    }
    let count = clusters.len().min(max_clusters as usize);
    for (i, cl) in clusters.iter().take(count).enumerate() {
        unsafe {
            *out_clusters.add(i) = RgbdClusterC {
                centroid: cl.centroid,
                half_extents: cl.half_extents,
                quat_world: cl.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]),
                point_count: cl.point_count,
                _pad: 0,
            };
        }
    }
    count as i32
}
