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
use fulcrum_simd::{
    CapsuleSetSoA, DepthCameraSpec, PointCloudSoA, cloud_capsules_min_dist,
    unproject_depth_mask_robot,
};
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
        mean_rgb: None,
    })
}

/// Project 3D cluster points back into a calibrated `(H, W, 3)` RGB image to compute
/// mean normalized color `[r, g, b]` in `[0.0, 1.0]` for appearance-aware global re-ID.
pub fn sample_cluster_rgb(
    pts: &[[f32; 3]],
    rgb_u8: &[u8],
    cam: &DepthCameraSpec,
) -> Option<[f32; 3]> {
    let w = cam.width.max(0) as usize;
    let h = cam.height.max(0) as usize;
    if pts.is_empty() || w == 0 || h == 0 || rgb_u8.len() < w * h * 3 {
        return None;
    }
    let y_sign = if cam.z_sign < 0.0 { -1.0f32 } else { 1.0f32 };
    let r = cam.cam_rot;
    let t = cam.cam_pos;
    let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    let mut cnt = 0u32;
    for p in pts {
        let dx = p[0] - t[0];
        let dy = p[1] - t[1];
        let dz = p[2] - t[2];
        // Camera coordinates p_c = R_c^T * (p_w - t_c)
        let xc = r[0] * dx + r[3] * dy + r[6] * dz;
        let yc = r[1] * dx + r[4] * dy + r[7] * dz;
        let zc = r[2] * dx + r[5] * dy + r[8] * dz;
        let d = cam.z_sign * zc;
        if d <= 0.04 {
            continue;
        }
        let u = (cam.fx * (xc / d) + cam.cx).round() as i32;
        let v = (y_sign * cam.fy * (yc / d) + cam.cy).round() as i32;
        if u >= 0 && u < cam.width && v >= 0 && v < cam.height {
            let off = ((v as usize) * w + (u as usize)) * 3;
            sr += rgb_u8[off] as f64;
            sg += rgb_u8[off + 1] as f64;
            sb += rgb_u8[off + 2] as f64;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return None;
    }
    let scale = 1.0 / (cnt as f64 * 255.0);
    Some([(sr * scale) as f32, (sg * scale) as f32, (sb * scale) as f32])
}

/// Split a 3D connected component when two side-by-side objects of sharply different heights
/// physically touch (e.g. a tall mug resting against a flat plate rim), while keeping concentric
/// open containers (tall rim surrounding a low interior floor) and small protrusions (mug handles)
/// intact as a single cluster.
fn split_side_by_side_height_regimes(
    comp_pts: &[[f32; 3]],
    table_z: f32,
    cell: f32,
    min_cluster_pts: usize,
) -> Vec<Vec<[f32; 3]>> {
    let col_cell = cell.max(0.010);
    let inv_col = 1.0 / col_cell;
    let mut cols: HashMap<(i32, i32), (f32, Vec<[f32; 3]>)> = HashMap::new();
    let mut z_peak = table_z;
    for &p in comp_pts {
        let key = ((p[0] * inv_col).floor() as i32, (p[1] * inv_col).floor() as i32);
        let entry = cols.entry(key).or_insert((f32::MIN, Vec::new()));
        if p[2] > entry.0 {
            entry.0 = p[2];
        }
        entry.1.push(p);
        if p[2] > z_peak {
            z_peak = p[2];
        }
    }
    let h_peak = z_peak - table_z;
    if h_peak < 0.050 || cols.len() < 8 {
        return vec![comp_pts.to_vec()];
    }

    let cliff_dz = (0.42 * h_peak).max(0.030);
    let mut visited: HashMap<(i32, i32), bool> = HashMap::with_capacity(cols.len());
    let mut raw_parts: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut q = VecDeque::new();

    for &start in cols.keys() {
        if visited.contains_key(&start) {
            continue;
        }
        visited.insert(start, true);
        q.push_back(start);
        let mut pts = Vec::new();
        while let Some(k) = q.pop_front() {
            let (zk, ref k_pts) = cols[&k];
            pts.extend_from_slice(k_pts);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nb = (k.0 + dx, k.1 + dy);
                if visited.contains_key(&nb) {
                    continue;
                }
                if let Some(&(znb, _)) = cols.get(&nb)
                    && (zk - znb).abs() <= cliff_dz
                {
                    visited.insert(nb, true);
                    q.push_back(nb);
                }
            }
        }
        raw_parts.push(pts);
    }

    let min_sub_pts = (min_cluster_pts * 4).max(32);
    let mut major: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut minor: Vec<Vec<[f32; 3]>> = Vec::new();
    for part in raw_parts {
        if part.len() >= min_sub_pts {
            major.push(part);
        } else {
            minor.push(part);
        }
    }
    if major.len() < 2 {
        return vec![comp_pts.to_vec()];
    }

    // Reabsorb tiny boundary/rim fragments into their nearest major XY sub-cluster.
    let centroids_xy: Vec<[f32; 2]> = major
        .iter()
        .map(|pts| {
            let n = pts.len() as f32;
            let sx: f32 = pts.iter().map(|p| p[0]).sum();
            let sy: f32 = pts.iter().map(|p| p[1]).sum();
            [sx / n, sy / n]
        })
        .collect();
    for frag in minor {
        for p in frag {
            let mut best = 0usize;
            let mut best_d2 = f32::MAX;
            for (i, c) in centroids_xy.iter().enumerate() {
                let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = i;
                }
            }
            major[best].push(p);
        }
    }

    // Validate every sub-cluster has standalone object span (>= 4.5 cm) and sits side-by-side
    // rather than concentrically inside another (protects basket/bowl/caddy interior floors).
    let mut fitted = Vec::with_capacity(major.len());
    for pts in &major {
        let Some(cl) = fit_oriented_cluster(pts, table_z) else {
            return vec![comp_pts.to_vec()];
        };
        let major_span = 2.0 * cl.half_extents[0].max(cl.half_extents[1]);
        if major_span < 0.045 {
            return vec![comp_pts.to_vec()];
        }
        fitted.push(cl);
    }
    let center_inside_obb_2d = |pt: [f32; 3], obb: &ObservedCluster| -> bool {
        let q = obb.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let yaw = 2.0 * q[3].atan2(q[0]);
        let (sy, cy) = yaw.sin_cos();
        let dx = pt[0] - obb.centroid[0];
        let dy = pt[1] - obb.centroid[1];
        let lx = (dx * cy + dy * sy).abs();
        let ly = (-dx * sy + dy * cy).abs();
        lx <= obb.half_extents[0] + 0.015 && ly <= obb.half_extents[1] + 0.015
    };
    for i in 0..fitted.len() {
        for j in (i + 1)..fitted.len() {
            let a = &fitted[i];
            let b = &fitted[j];
            let dist_xy = (a.centroid[0] - b.centroid[0]).hypot(a.centroid[1] - b.centroid[1]);
            let r_a = 0.5 * (a.half_extents[0] + a.half_extents[1]);
            let r_b = 0.5 * (b.half_extents[0] + b.half_extents[1]);
            if dist_xy < 0.62 * (r_a + r_b)
                || center_inside_obb_2d(a.centroid, b)
                || center_inside_obb_2d(b.centroid, a)
            {
                return vec![comp_pts.to_vec()];
            }
        }
    }
    major
}

/// Extract disconnected 3D foreground object clusters above `table_z` via fast voxel BFS.
pub fn extract_foreground_clusters(
    cloud: &PointCloudSoA,
    table_z: f32,
    cfg: &DepthPerceptionConfig,
) -> Vec<ObservedCluster> {
    extract_foreground_clusters_rgb(cloud, table_z, cfg, None)
}

/// Extract disconnected 3D foreground clusters and optionally sample calibrated mean RGB color.
pub fn extract_foreground_clusters_rgb(
    cloud: &PointCloudSoA,
    table_z: f32,
    cfg: &DepthPerceptionConfig,
    rgb_cam: Option<(&[u8], &DepthCameraSpec)>,
) -> Vec<ObservedCluster> {
    let cell = (cfg.voxel_size_m * 1.40).max(0.009);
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
        for sub_pts in split_side_by_side_height_regimes(
            &comp_pts,
            table_z,
            cell,
            cfg.min_cluster_pts as usize,
        ) {
            if sub_pts.len() < cfg.min_cluster_pts as usize {
                continue;
            }
            if let Some(mut cl) = fit_oriented_cluster(&sub_pts, table_z) {
                // Reject background walls/fixtures wider than 45 cm across a single axis.
                if cl.half_extents[0] < 0.24 && cl.half_extents[1] < 0.24 && cl.half_extents[2] < 0.24 {
                    if let Some((rgb_u8, cam)) = rgb_cam {
                        cl.mean_rgb = sample_cluster_rgb(&sub_pts, rgb_u8, cam);
                    }
                    clusters.push(cl);
                }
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
    pub mean_rgb: [f32; 3],
    pub point_count: u32,
    pub has_rgb: u32,
    pub _pad: u32,
}

/// C-ABI entry point: process a single calibrated metric depth frame (+ optional RGB + optional 2D mask)
/// directly in native Rust + C11/NEON and return discovered 3D oriented clusters + `table_z`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fulcrum_rgbd_extract_clusters(
    depth_m: *const f32,
    rgb_u8: *const u8,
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
    let rgb_slice = if rgb_u8.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(rgb_u8, n_px * 3) })
    };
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
    unproject_depth_mask_robot(
        depth_slice,
        mask_slice,
        &cam_spec,
        cfg.ws_min,
        cfg.ws_max,
        &empty_caps,
        cfg.robot_pad_m,
        &mut cloud,
    );
    let caller_tz = if !mask_u8.is_null() && !out_table_z.is_null() {
        let v = unsafe { *out_table_z };
        if v.is_finite() { Some(v) } else { None }
    } else {
        None
    };
    let tz = caller_tz
        .or_else(|| estimate_table_z(&cloud, 0.008))
        .unwrap_or(cfg.ws_min[2]);
    let clusters = extract_foreground_clusters_rgb(
        &cloud,
        tz,
        &cfg,
        rgb_slice.map(|s| (s, &cam_spec)),
    );
    if !out_table_z.is_null() {
        unsafe {
            *out_table_z = tz;
        }
    }
    let count = clusters.len().min(max_clusters as usize);
    for (i, cl) in clusters.iter().take(count).enumerate() {
        let (rgb_out, has_rgb) = match cl.mean_rgb {
            Some(c) => (c, 1u32),
            None => ([0.0; 3], 0u32),
        };
        unsafe {
            *out_clusters.add(i) = RgbdClusterC {
                centroid: cl.centroid,
                half_extents: cl.half_extents,
                quat_world: cl.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]),
                mean_rgb: rgb_out,
                point_count: cl.point_count,
                has_rgb,
                _pad: 0,
            };
        }
    }
    count as i32
}

/// C-ABI whole-arm C11/NEON swept-capsule clearance check directly against a live calibrated depth frame.
///
/// Unprojects `depth_m` while masking out the robot's current body capsules (`cur_arm_caps`),
/// strips the flat table surface (`z < table_z + 0.008`) and optional target/held exclusion AABBs,
/// then computes exact minimum signed distance to every candidate `query_caps` via ARM64 NEON SIMD.
/// Each capsule in `cur_arm_caps` / `query_caps` is packed as 7 floats: `[ax, ay, az, bx, by, bz, rad]`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fulcrum_check_capsules_against_depth_cloud(
    depth_m: *const f32,
    cam: *const DepthCameraSpec,
    ws_min: *const f32,
    ws_max: *const f32,
    table_z: f32,
    robot_pad_m: f32,
    cur_arm_caps: *const f32,
    n_cur_caps: u32,
    query_caps: *const f32,
    n_query_caps: u32,
    exclude_aabbs: *const f32,
    n_exclude: u32,
    out_worst_capsule: *mut i32,
) -> f32 {
    if depth_m.is_null() || cam.is_null() || query_caps.is_null() || n_query_caps == 0 {
        return -1.0;
    }
    let cam_spec = unsafe { *cam };
    let n_px = (cam_spec.width.max(0) as usize) * (cam_spec.height.max(0) as usize);
    if n_px == 0 {
        return f32::MAX;
    }
    let depth_slice = unsafe { std::slice::from_raw_parts(depth_m, n_px) };
    let mn = if !ws_min.is_null() {
        let s = unsafe { std::slice::from_raw_parts(ws_min, 3) };
        [s[0], s[1], s[2]]
    } else {
        [-2.0, -2.0, -1.0]
    };
    let mx = if !ws_max.is_null() {
        let s = unsafe { std::slice::from_raw_parts(ws_max, 3) };
        [s[0], s[1], s[2]]
    } else {
        [2.0, 2.0, 2.5]
    };

    let mut cur_set = CapsuleSetSoA::default();
    if !cur_arm_caps.is_null() && n_cur_caps > 0 {
        let s = unsafe { std::slice::from_raw_parts(cur_arm_caps, (n_cur_caps as usize) * 7) };
        for i in 0..(n_cur_caps as usize) {
            let b = i * 7;
            cur_set.push([s[b], s[b + 1], s[b + 2]], [s[b + 3], s[b + 4], s[b + 5]], s[b + 6]);
        }
    }

    let mut cloud = PointCloudSoA::with_capacity(n_px / 4);
    unproject_depth_mask_robot(
        depth_slice,
        None,
        &cam_spec,
        mn,
        mx,
        &cur_set,
        robot_pad_m.max(0.012),
        &mut cloud,
    );

    // Strip table plane and any caller-excluded target/held object AABBs (`[cx, cy, cz, hx, hy, hz]`).
    let excl = if !exclude_aabbs.is_null() && n_exclude > 0 {
        unsafe { std::slice::from_raw_parts(exclude_aabbs, (n_exclude as usize) * 6) }
    } else {
        &[]
    };
    let z_cut = table_z + 0.008;
    let mut write = 0usize;
    'pts: for r in 0..cloud.len() {
        let (px, py, pz) = (cloud.x[r], cloud.y[r], cloud.z[r]);
        if pz < z_cut {
            continue;
        }
        for e in 0..(n_exclude as usize) {
            let b = e * 6;
            if (px - excl[b]).abs() <= excl[b + 3]
                && (py - excl[b + 1]).abs() <= excl[b + 4]
                && (pz - excl[b + 2]).abs() <= excl[b + 5]
            {
                continue 'pts;
            }
        }
        cloud.x[write] = px;
        cloud.y[write] = py;
        cloud.z[write] = pz;
        write += 1;
    }
    cloud.x.truncate(write);
    cloud.y.truncate(write);
    cloud.z.truncate(write);

    let mut q_set = CapsuleSetSoA::default();
    let qs = unsafe { std::slice::from_raw_parts(query_caps, (n_query_caps as usize) * 7) };
    for i in 0..(n_query_caps as usize) {
        let b = i * 7;
        q_set.push([qs[b], qs[b + 1], qs[b + 2]], [qs[b + 3], qs[b + 4], qs[b + 5]], qs[b + 6]);
    }
    let (min_d, worst) = cloud_capsules_min_dist(&cloud, &q_set);
    if !out_worst_capsule.is_null() {
        unsafe {
            *out_worst_capsule = if min_d == f32::MAX { -1 } else { worst as i32 };
        }
    }
    min_d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touching_mug_and_plate_split_while_open_basket_stays_intact() {
        let table_z = 0.42f32;
        let cfg = DepthPerceptionConfig {
            voxel_size_m: 0.007,
            ..DepthPerceptionConfig::default()
        };

        // Case 1: Flat plate (12 cm wide, 1.5 cm tall) touching a tall mug (8 cm wide, 11 cm tall).
        let mut cloud = PointCloudSoA::default();
        for ix in 0..16 {
            for iy in 0..16 {
                let x = -0.02 + (ix as f32 - 7.5) * 0.007;
                let y = -0.27 + (iy as f32 - 7.5) * 0.007;
                if (x + 0.02).hypot(y + 0.27) <= 0.058 {
                    cloud.push([x, y, table_z + 0.015]);
                }
            }
        }
        for ix in 0..14 {
            for iy in 0..14 {
                let x = -0.095 + (ix as f32 - 6.5) * 0.007;
                let y = -0.220 + (iy as f32 - 6.5) * 0.007;
                let r = (x + 0.095).hypot(y + 0.220);
                if (0.030..=0.042).contains(&r) {
                    for iz in 2..=14 {
                        cloud.push([x, y, table_z + iz as f32 * 0.008]);
                    }
                }
            }
        }
        let split = extract_foreground_clusters(&cloud, table_z, &cfg);
        assert_eq!(split.len(), 2, "touching mug and plate must split into 2 clusters: {split:?}");

        // Case 2: Concentric hollow basket (16 cm outer tall rim + 11 cm flat interior floor) stays 1 cluster.
        let mut basket = PointCloudSoA::default();
        for ix in 0..24 {
            for iy in 0..24 {
                let x = (ix as f32 - 11.5) * 0.007;
                let y = 0.24 + (iy as f32 - 11.5) * 0.007;
                let dx = x.abs();
                let dy = (y - 0.24).abs();
                if dx <= 0.08 && dy <= 0.08 {
                    if dx >= 0.064 || dy >= 0.064 {
                        for iz in 2..=18 {
                            basket.push([x, y, table_z + iz as f32 * 0.008]);
                        }
                    } else {
                        basket.push([x, y, table_z + 0.016]);
                    }
                }
            }
        }
        let basket_cl = extract_foreground_clusters(&basket, table_z, &cfg);
        assert_eq!(basket_cl.len(), 1, "concentric hollow basket must stay 1 intact cluster: {basket_cl:?}");
    }
}
