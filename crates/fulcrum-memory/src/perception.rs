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
use crate::affordance::{ClusterAffordanceC, analyze_cluster_affordance};
use crate::denoise;
use crate::doubt::Signs;
use crate::segment;
use crate::transparent;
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
    if n > 0 {
        Some((sum / n as f64) as f32)
    } else {
        Some(lo + 0.5 * bin)
    }
}

/// Table-margin multiple of the measured table noise: points within this many sigmas above the table
/// are treated as table surface rather than an object.
const TABLE_NOISE_SIGMAS: f32 = 3.0;

/// Standard deviation of the depth noise on the table surface, measured from the frame itself as the
/// robust spread (1.4826 x MAD) of points within 12 mm of `table_z`. A structured-light sensor's noise
/// grows with range, so a fixed table margin is too tight for far surfaces and wasteful for near ones.
/// Clamped to [0.5 mm, 20 mm]; returns 0 when the table has too few points to measure.
pub fn table_noise_sigma_m(cloud: &PointCloudSoA, table_z: f32) -> f32 {
    const BAND_M: f32 = 0.012;
    let mut zs: Vec<f32> = cloud
        .z
        .iter()
        .copied()
        .filter(|z| (z - table_z).abs() <= BAND_M)
        .collect();
    if zs.len() < 16 {
        return 0.0;
    }
    zs.sort_by(f32::total_cmp);
    let med = zs[zs.len() / 2];
    let mut dev: Vec<f32> = zs.iter().map(|z| (z - med).abs()).collect();
    dev.sort_by(f32::total_cmp);
    (1.4826 * dev[dev.len() / 2]).clamp(0.0005, 0.02)
}

/// Yaw in `[0, pi/2)` minimizing the XY bounding-rectangle area of `pts` (coarse 3° sweep, then
/// 0.25° refinement). A rectangle's area is periodic in a quarter turn, so this range is complete.
fn min_area_rect_yaw(pts: &[[f32; 3]], mx: f64, my: f64) -> f64 {
    let area = |yaw: f64| {
        let (s, c) = yaw.sin_cos();
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in pts {
            let (dx, dy) = (p[0] as f64 - mx, p[1] as f64 - my);
            let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
            (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
        }
        (u1 - u0) * (v1 - v0)
    };
    let best_in = |lo: f64, step: f64, n: usize| {
        (0..n)
            .map(|i| lo + step * i as f64)
            .min_by(|a, b| area(*a).total_cmp(&area(*b)))
            .unwrap_or(0.0)
    };
    let coarse_step = 3f64.to_radians();
    let coarse = best_in(0.0, coarse_step, 30);
    let fine_step = 0.25f64.to_radians();
    best_in(coarse - coarse_step, fine_step, 25)
}

/// Fit an oriented 3D bounding box (centroid, 2D PCA yaw quaternion, half-extents) to `pts`.
/// Applies physically grounded tabletop completion down to `table_z` when single-view depth
/// only sees an object's top/side surfaces.
pub fn fit_oriented_cluster(pts: &[[f32; 3]], table_z: f32) -> Option<ObservedCluster> {
    fit_oriented_cluster_with_noise(pts, table_z, 0.0)
}

/// Noise-aware oriented cluster fit: when `noise_sigma_m > 0.003` and `pts.len() >= 20`, trims
/// statistical 5% tail outliers along principal axes and Z so `10 mm` depth noise does not bloat
/// object half-extents.
pub fn fit_oriented_cluster_with_noise(
    pts: &[[f32; 3]],
    table_z: f32,
    noise_sigma_m: f32,
) -> Option<ObservedCluster> {
    if pts.len() < 4 {
        return None;
    }
    let n = pts.len() as f64;
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for p in pts {
        mx += p[0] as f64;
        my += p[1] as f64;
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
    let spread = (diff * diff + 4.0 * cxy * cxy).sqrt();
    let trace = cxx + cyy;
    // PCA yaw is only defined for an elongated footprint; for near-isotropic ones (squares,
    // cylinders) it fits sensor noise, so fall back to the minimum-area bounding rectangle.
    let yaw = if trace > 1e-12 && spread > 0.25 * trace {
        0.5 * (2.0 * cxy).atan2(diff)
    } else {
        min_area_rect_yaw(pts, mx, my)
    };
    let (sy, cy) = yaw.sin_cos();

    let (u_min, u_max, v_min, v_max, z_min, z_max) = if noise_sigma_m > 0.003 && pts.len() >= 20 {
        let mut uvz: Vec<([f64; 2], f32)> = pts
            .iter()
            .map(|p| {
                let dx = p[0] as f64 - mx;
                let dy = p[1] as f64 - my;
                ([dx * cy + dy * sy, -dx * sy + dy * cy], p[2])
            })
            .collect();
        denoise::trimmed_box_bounds(&mut uvz, 0.05)
    } else {
        let mut u_min = f64::MAX;
        let mut u_max = f64::MIN;
        let mut v_min = f64::MAX;
        let mut v_max = f64::MIN;
        let mut z_min = f32::MAX;
        let mut z_max = f32::MIN;
        for p in pts {
            let dx = p[0] as f64 - mx;
            let dy = p[1] as f64 - my;
            let u = dx * cy + dy * sy;
            let v = -dx * sy + dy * cy;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
            z_min = z_min.min(p[2]);
            z_max = z_max.max(p[2]);
        }
        (u_min, u_max, v_min, v_max, z_min, z_max)
    };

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
    // A round top rim (bowl, mug, plate) gives a truncated bounding box whose mid is biased by handles
    // and visible side walls; the circle through its rim is the object centre when the fit is accepted.
    // Otherwise, for tall objects / curved domes (`z_max - base_z > 0.045`), center XY from the
    // upper crown (`z >= z_max - 0.025`) when populated so single-side wall foreshortening does not skew XY.
    let (cx, cy_w) = match rim_circle_centre(pts, z_max, hx.max(hy)) {
        Some([x, y]) => (x as f64, y as f64),
        None if (z_max - base_z) > 0.045 => {
            let z_band = z_max - 0.025;
            let mut tu_min = f64::MAX;
            let mut tu_max = f64::MIN;
            let mut tv_min = f64::MAX;
            let mut tv_max = f64::MIN;
            let mut count = 0usize;
            for p in pts {
                if p[2] >= z_band {
                    let dx = p[0] as f64 - mx;
                    let dy = p[1] as f64 - my;
                    let u = dx * cy + dy * sy;
                    let v = -dx * sy + dy * cy;
                    tu_min = tu_min.min(u);
                    tu_max = tu_max.max(u);
                    tv_min = tv_min.min(v);
                    tv_max = tv_max.max(v);
                    count += 1;
                }
            }
            if count >= 10 && (tu_max - tu_min) > 0.55 * (u_max - u_min) {
                let tum = 0.5 * (tu_min + tu_max);
                let tvm = 0.5 * (tv_min + tv_max);
                (mx + tum * cy - tvm * sy, my + tum * sy + tvm * cy)
            } else {
                (cx, cy_w)
            }
        }
        None => (cx, cy_w),
    };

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

/// Sampling scale of a point set: the median nearest-neighbour spacing (the depth/voxel resolution the
/// points were quantized to). Used as the noise scale for the rim band, the boundary bins and the fit gate.
fn sampling_scale_m(pts: &[[f32; 3]]) -> f32 {
    let mut nn = nearest_neighbour_dists(pts);
    nn.sort_by(f32::total_cmp);
    nn.get(nn.len() / 2).copied().unwrap_or(0.0)
}

/// Exact nearest-neighbour distance of every point (to any other point), via a uniform hash grid.
/// The cell size is the spacing of a surface sampled at this density (sqrt of the two largest extents
/// over the point count), so a ring search of a few cells usually finds the nearest point. A point whose
/// search needs more than `MAX_RING` rings falls back to a full scan, so the result is always exact.
fn nearest_neighbour_dists(pts: &[[f32; 3]]) -> Vec<f32> {
    const MAX_RING: i32 = 6;
    let n = pts.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mut ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    ext.sort_by(f32::total_cmp);
    let (e1, e2) = (ext[2], ext[1]);
    let mut h = (e1 * e2 / n as f32).sqrt();
    if !(h > 1e-6) {
        h = (e1 / n as f32).max(1e-6);
    }
    let inv = 1.0 / h;
    let key = |p: &[f32; 3]| {
        (
            (p[0] * inv).floor() as i32,
            (p[1] * inv).floor() as i32,
            (p[2] * inv).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    let dist = |a: &[f32; 3], b: &[f32; 3]| {
        let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    pts.iter()
        .enumerate()
        .map(|(i, a)| {
            let (kx, ky, kz) = key(a);
            let mut best = f32::MAX;
            let mut exact = false;
            for r in 0..=MAX_RING {
                for dx in -r..=r {
                    for dy in -r..=r {
                        for dz in -r..=r {
                            if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                                continue;
                            }
                            if let Some(cell) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                                for &j in cell {
                                    if j != i {
                                        best = best.min(dist(a, &pts[j]));
                                    }
                                }
                            }
                        }
                    }
                }
                // Points outside ring r are at least r cells away from `a`.
                if best <= r as f32 * h {
                    exact = true;
                    break;
                }
            }
            if !exact {
                best = pts
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, b)| dist(a, b))
                    .fold(f32::MAX, f32::min);
            }
            best
        })
        .collect()
}

/// Solve a 3x3 linear system by Cramer's rule.
fn solve3(m: [[f64; 3]; 3], y: [f64; 3]) -> Option<[f64; 3]> {
    let det = |a: [[f64; 3]; 3]| {
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    let d = det(m);
    if d.abs() < 1e-12 {
        return None;
    }
    let mut out = [0.0; 3];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut a = m;
        for r in 0..3 {
            a[r][k] = y[r];
        }
        *slot = det(a) / d;
    }
    Some(out)
}

/// Algebraic (Kåsa) least-squares circle through `q`: returns `(cx, cy, r)`.
fn kasa_circle(q: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    let n = q.len() as f64;
    let (mx, my) = (
        q.iter().map(|p| p[0]).sum::<f64>() / n,
        q.iter().map(|p| p[1]).sum::<f64>() / n,
    );
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut szz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in q {
        let (u, v) = (p[0] - mx, p[1] - my);
        let z = u * u + v * v;
        szz += z;
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * z;
        svvv += v * z;
    }
    // u^2+v^2 = 2a u + 2b v + c over centred coordinates; the rows are the normal equations.
    let m = [[suu, suv, 0.0], [suv, svv, 0.0], [0.0, 0.0, n]];
    let rhs = [suuu, svvv, szz];
    let sol = solve3(m, rhs)?;
    let (a, b) = (0.5 * sol[0], 0.5 * sol[1]);
    let r2 = sol[2] + a * a + b * b;
    (r2 > 0.0).then(|| (mx + a, my + b, r2.sqrt()))
}

/// Centre of the circle through the outer boundary of the top rim band, or `None` when the points do not
/// look like a round top. Boundary: the farthest band point in each angular bin (a filled disc gives its
/// edge, a ring its outer edge). Gates: RMS residual below the sampling scale, and a radius consistent with
/// the cluster's extent (a partial arc can only be smaller than the full object, never much larger).
fn rim_circle_centre(pts: &[[f32; 3]], z_max: f32, max_half_extent: f32) -> Option<[f32; 2]> {
    let scale = sampling_scale_m(pts);
    if !(scale > 0.0) {
        return None;
    }
    let band: Vec<[f64; 3]> = pts
        .iter()
        .filter(|p| p[2] >= z_max - scale)
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    if band.len() < 8 {
        return None;
    }
    let n = band.len() as f64;
    let (mx, my) = (
        band.iter().map(|p| p[0]).sum::<f64>() / n,
        band.iter().map(|p| p[1]).sum::<f64>() / n,
    );
    let bins =
        ((2.0 * std::f64::consts::PI * max_half_extent as f64) / scale as f64).ceil() as usize;
    if bins < 8 {
        return None;
    }
    let mut far: Vec<Option<(f64, [f64; 2])>> = vec![None; bins];
    for p in &band {
        let (dx, dy) = (p[0] - mx, p[1] - my);
        let rad = dx.hypot(dy);
        if rad <= 0.0 {
            continue;
        }
        let k = (((dy.atan2(dx) + std::f64::consts::PI) / (2.0 * std::f64::consts::PI))
            * bins as f64)
            .floor() as usize;
        let k = k.min(bins - 1);
        if far[k].is_none_or(|(r, _)| rad > r) {
            far[k] = Some((rad, [p[0], p[1]]));
        }
    }
    let boundary: Vec<[f64; 2]> = far.into_iter().flatten().map(|(_, p)| p).collect();
    if boundary.len() < 8 {
        return None;
    }
    let (cx, cy, r) = kasa_circle(&boundary)?;
    // One refit on the inliers (boundary points within two sampling scales of the first circle).
    let s = scale as f64;
    let inliers: Vec<[f64; 2]> = boundary
        .iter()
        .copied()
        .filter(|p| ((p[0] - cx).hypot(p[1] - cy) - r).abs() < 2.0 * s)
        .collect();
    let (cx, cy, r) = if inliers.len() >= 8 && inliers.len() < boundary.len() {
        kasa_circle(&inliers)?
    } else {
        (cx, cy, r)
    };
    let used: Vec<f64> = boundary
        .iter()
        .map(|p| (p[0] - cx).hypot(p[1] - cy) - r)
        .filter(|e| e.abs() < 2.0 * s)
        .collect();
    if used.len() < 8 {
        return None;
    }
    let rms = (used.iter().map(|e| e * e).sum::<f64>() / used.len() as f64).sqrt();
    let ext = max_half_extent as f64;
    // The circle must match the cluster's own extent: a truncated disc reaches its full radius along
    // the untruncated axis, so the largest half-extent is the radius within one sampling scale.
    let radius_ok = (r - ext).abs() <= s;
    (rms < 0.5 * s && radius_ok).then_some([cx as f32, cy as f32])
}

/// Project one 3D point into calibrated `(H, W, 3)` RGB image and return normalized `[r, g, b]`.
#[inline]
fn sample_point_rgb(p: [f32; 3], rgb_u8: &[u8], cam: &DepthCameraSpec) -> Option<[f32; 3]> {
    let w = cam.width.max(0) as usize;
    let h = cam.height.max(0) as usize;
    if w == 0 || h == 0 || rgb_u8.len() < w * h * 3 {
        return None;
    }
    let y_sign = if cam.z_sign < 0.0 { -1.0f32 } else { 1.0f32 };
    let r = cam.cam_rot;
    let t = cam.cam_pos;
    let dx = p[0] - t[0];
    let dy = p[1] - t[1];
    let dz = p[2] - t[2];
    let xc = r[0] * dx + r[3] * dy + r[6] * dz;
    let yc = r[1] * dx + r[4] * dy + r[7] * dz;
    let zc = r[2] * dx + r[5] * dy + r[8] * dz;
    let d = cam.z_sign * zc;
    if d <= 0.04 {
        return None;
    }
    let u = (cam.fx * (xc / d) + cam.cx).round() as i32;
    let v = (y_sign * cam.fy * (yc / d) + cam.cy).round() as i32;
    if u >= 0 && u < cam.width && v >= 0 && v < cam.height {
        let off = ((v as usize) * w + (u as usize)) * 3;
        Some([
            rgb_u8[off] as f32 / 255.0,
            rgb_u8[off + 1] as f32 / 255.0,
            rgb_u8[off + 2] as f32 / 255.0,
        ])
    } else {
        None
    }
}

/// Project 3D cluster points back into a calibrated `(H, W, 3)` RGB image to compute
/// mean normalized color `[r, g, b]` AND internal chromatic std-dev `rgb_std` for appearance re-ID.
pub fn sample_cluster_rgb_stats(
    pts: &[[f32; 3]],
    rgb_u8: &[u8],
    cam: &DepthCameraSpec,
) -> Option<([f32; 3], f32)> {
    if pts.is_empty() {
        return None;
    }
    let mut samples = Vec::with_capacity(pts.len());
    let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    for &p in pts {
        if let Some(c) = sample_point_rgb(p, rgb_u8, cam) {
            sr += c[0] as f64;
            sg += c[1] as f64;
            sb += c[2] as f64;
            samples.push(c);
        }
    }
    if samples.is_empty() {
        return None;
    }
    let n = samples.len() as f64;
    let mean = [(sr / n) as f32, (sg / n) as f32, (sb / n) as f32];
    let var = samples
        .iter()
        .map(|c| {
            ((c[0] - mean[0]).powi(2) + (c[1] - mean[1]).powi(2) + (c[2] - mean[2]).powi(2)) as f64
                / 3.0
        })
        .sum::<f64>()
        / n;
    Some((mean, (var.sqrt() as f32).clamp(0.0, 1.0)))
}

/// Brightness-free colour spread of a cluster: the RMS deviation of its pixels' chromaticity (`rgb / (r+g+b)`)
/// from their mean. Shading scales all channels together, so unlike `rgb_std` this measures hue/saturation
/// variation only. `None` without RGB samples.
pub fn sample_cluster_chroma_std(
    pts: &[[f32; 3]],
    rgb_u8: &[u8],
    cam: &DepthCameraSpec,
) -> Option<f32> {
    let chroma: Vec<[f32; 3]> = pts
        .iter()
        .filter_map(|&p| sample_point_rgb(p, rgb_u8, cam))
        .filter_map(|c| {
            let sum = c[0] + c[1] + c[2];
            (sum > f32::EPSILON).then(|| [c[0] / sum, c[1] / sum, c[2] / sum])
        })
        .collect();
    if chroma.is_empty() {
        return None;
    }
    let n = chroma.len() as f32;
    let mean = chroma
        .iter()
        .fold([0.0f32; 3], |a, c| [a[0] + c[0], a[1] + c[1], a[2] + c[2]]);
    let mean = [mean[0] / n, mean[1] / n, mean[2] / n];
    let var = chroma
        .iter()
        .map(|c| (c[0] - mean[0]).powi(2) + (c[1] - mean[1]).powi(2) + (c[2] - mean[2]).powi(2))
        .sum::<f32>()
        / n;
    Some(var.sqrt())
}

/// Project 3D cluster points back into a calibrated `(H, W, 3)` RGB image to compute
/// mean normalized color `[r, g, b]` in `[0.0, 1.0]` for appearance-aware global re-ID.
pub fn sample_cluster_rgb(
    pts: &[[f32; 3]],
    rgb_u8: &[u8],
    cam: &DepthCameraSpec,
) -> Option<[f32; 3]> {
    sample_cluster_rgb_stats(pts, rgb_u8, cam).map(|(m, _)| m)
}

/// Split two touching same-height objects of distinct color (e.g. a red can pressed flush against
/// a blue can with 0 mm gap) across sharp 2D XY column-color boundaries, while preserving single
/// two-tone objects (e.g. a half-yellow/half-white mug) by requiring every split sub-cluster to have
/// full standalone 2D object thickness (`2 * min_he >= 4.8 cm`) and side-by-side separation.
fn split_touching_color_plateaus(
    comp_pts: &[[f32; 3]],
    table_z: f32,
    _cell: f32,
    min_cluster_pts: usize,
    rgb_cam: Option<(&[u8], &DepthCameraSpec)>,
) -> Vec<Vec<[f32; 3]>> {
    let Some((rgb_u8, cam)) = rgb_cam else {
        return vec![comp_pts.to_vec()];
    };
    let Some(whole) = fit_oriented_cluster(comp_pts, table_z) else {
        return vec![comp_pts.to_vec()];
    };
    if 2.0 * whole.half_extents[0].max(whole.half_extents[1]) < 0.096 {
        return vec![comp_pts.to_vec()];
    }

    let col_cell = 0.010f32;
    let inv_col = 1.0 / col_cell;
    let mut cols: HashMap<(i32, i32), ([f32; 3], u32, Vec<[f32; 3]>)> = HashMap::new();
    for &p in comp_pts {
        let Some(rgb) = sample_point_rgb(p, rgb_u8, cam) else {
            return vec![comp_pts.to_vec()];
        };
        let key = (
            (p[0] * inv_col).floor() as i32,
            (p[1] * inv_col).floor() as i32,
        );
        let entry = cols.entry(key).or_insert(([0.0; 3], 0, Vec::new()));
        entry.0[0] += rgb[0];
        entry.0[1] += rgb[1];
        entry.0[2] += rgb[2];
        entry.1 += 1;
        entry.2.push(p);
    }
    if cols.len() < 10 {
        return vec![comp_pts.to_vec()];
    }
    for v in cols.values_mut() {
        let inv = 1.0 / (v.1.max(1) as f32);
        v.0[0] *= inv;
        v.0[1] *= inv;
        v.0[2] *= inv;
    }

    let color_dist = |a: [f32; 3], b: [f32; 3]| -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    let mut visited: HashMap<(i32, i32), bool> = HashMap::with_capacity(cols.len());
    let mut parts: Vec<(Vec<[f32; 3]>, [f32; 3])> = Vec::new();
    let mut q = VecDeque::new();
    let mut starts: Vec<_> = cols.keys().copied().collect();
    starts.sort_unstable();
    for start in starts {
        if visited.contains_key(&start) {
            continue;
        }
        visited.insert(start, true);
        q.push_back(start);
        let mut pts = Vec::new();
        let mut rgb_acc = [0.0f64; 3];
        let mut col_cnt = 0usize;
        while let Some(k) = q.pop_front() {
            let (ck, _, ref k_pts) = cols[&k];
            pts.extend_from_slice(k_pts);
            rgb_acc[0] += ck[0] as f64;
            rgb_acc[1] += ck[1] as f64;
            rgb_acc[2] += ck[2] as f64;
            col_cnt += 1;
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nb = (k.0 + dx, k.1 + dy);
                if visited.contains_key(&nb) {
                    continue;
                }
                if let Some(&(cnb, _, _)) = cols.get(&nb)
                    && color_dist(ck, cnb) <= 0.28
                {
                    visited.insert(nb, true);
                    q.push_back(nb);
                }
            }
        }
        let inv = 1.0 / (col_cnt.max(1) as f64);
        parts.push((
            pts,
            [
                (rgb_acc[0] * inv) as f32,
                (rgb_acc[1] * inv) as f32,
                (rgb_acc[2] * inv) as f32,
            ],
        ));
    }

    let min_sub_pts = (min_cluster_pts * 4).max(32);
    let major: Vec<(Vec<[f32; 3]>, [f32; 3])> = parts
        .into_iter()
        .filter(|(pts, _)| pts.len() >= min_sub_pts)
        .collect();
    if major.len() < 2 {
        return vec![comp_pts.to_vec()];
    }

    let mut fitted = Vec::with_capacity(major.len());
    for (pts, mean_c) in &major {
        let Some(cl) = fit_oriented_cluster(pts, table_z) else {
            return vec![comp_pts.to_vec()];
        };
        // Guard against splitting a single two-tone mug/box in half while allowing elongated
        // curved fruit (e.g. 19 cm yellow banana touching a 26 cm plate rim) to separate cleanly.
        let min_span = 2.0 * cl.half_extents[0].min(cl.half_extents[1]);
        let max_span = 2.0 * cl.half_extents[0].max(cl.half_extents[1]);
        if min_span < 0.036 || (max_span / min_span.max(1e-4)) > 3.4 {
            return vec![comp_pts.to_vec()];
        }
        fitted.push((cl, *mean_c));
    }
    for i in 0..fitted.len() {
        for j in (i + 1)..fitted.len() {
            let (ref a, ca) = fitted[i];
            let (ref b, cb) = fitted[j];
            let dist_xy = (a.centroid[0] - b.centroid[0]).hypot(a.centroid[1] - b.centroid[1]);
            let r_a = 0.5 * (a.half_extents[0] + a.half_extents[1]);
            let r_b = 0.5 * (b.half_extents[0] + b.half_extents[1]);
            if dist_xy < 0.76 * (r_a + r_b) || color_dist(ca, cb) < 0.25 {
                return vec![comp_pts.to_vec()];
            }
        }
    }
    major.into_iter().map(|(pts, _)| pts).collect()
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
        let key = (
            (p[0] * inv_col).floor() as i32,
            (p[1] * inv_col).floor() as i32,
        );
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

    let mut starts: Vec<_> = cols.keys().copied().collect();
    starts.sort_unstable();
    for start in starts {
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

/// Split a connected component at the height of its largest horizontal footprint step, when one object
/// rests on another (e.g. a bowl on a ramekin) and the two are touching in depth so BFS merged them.
///
/// The footprint radius (90th percentile of the distance to the component centroid, per voxel-height band)
/// is compared between adjacent bands. A step larger than one voxel cell (the depth/voxel resolution, the
/// only scale used) with at least `min_sub` points on both sides is a stack boundary. Each part reports its
/// support height: the table for the lower part, the lower part's top for the upper part, so the upper
/// part's base is not completed down to the table.
fn split_stacked_footprint_steps(
    comp_pts: &[[f32; 3]],
    table_z: f32,
    cell: f32,
    min_cluster_pts: usize,
    colour_of: &dyn Fn([f32; 3]) -> Option<[f32; 3]>,
) -> Vec<(Vec<[f32; 3]>, f32)> {
    let min_sub = (min_cluster_pts * 4).max(32);
    let whole = || vec![(comp_pts.to_vec(), table_z)];
    // A geometry step alone also appears inside one object (a plate's foot ring to its rim), so a stack
    // boundary also needs an appearance discontinuity: the colour just below and just above the cut must
    // differ by more than each part's own colour spread. Without colour there is no evidence of two bodies.
    let coloured: Vec<([f32; 3], [f32; 3])> = comp_pts
        .iter()
        .filter_map(|&p| colour_of(p).map(|c| (p, c)))
        .collect();
    if comp_pts.len() < 2 * min_sub || coloured.len() * 2 < comp_pts.len() {
        return whole();
    }
    let n = comp_pts.len() as f32;
    let cx = comp_pts.iter().map(|p| p[0]).sum::<f32>() / n;
    let cy = comp_pts.iter().map(|p| p[1]).sum::<f32>() / n;
    let z0 = comp_pts.iter().map(|p| p[2]).fold(f32::MAX, f32::min);
    let band = cell.max(0.010);
    let mut radii: std::collections::BTreeMap<i32, Vec<f32>> = std::collections::BTreeMap::new();
    for p in comp_pts {
        let b = ((p[2] - z0) / band).floor() as i32;
        radii
            .entry(b)
            .or_default()
            .push((p[0] - cx).hypot(p[1] - cy));
    }
    // (band, point count, 90th percentile radius) per occupied band, ascending in height.
    let rows: Vec<(i32, usize, f32)> = radii
        .into_iter()
        .map(|(b, mut rs)| {
            rs.sort_by(f32::total_cmp);
            let k = ((rs.len() - 1) as f32 * 0.9).round() as usize;
            (b, rs.len(), rs[k])
        })
        .collect();
    let total = comp_pts.len();
    let mut below = 0usize;
    let mut candidates: Vec<(f32, i32)> = Vec::new(); // (step, first band of the upper part)
    for w in rows.windows(2) {
        let (b0, n0, r0) = w[0];
        let (b1, _, r1) = w[1];
        below += n0;
        if b1 != b0 + 1 {
            continue;
        }
        let step = (r1 - r0).abs();
        if step > cell && below >= min_sub && total - below >= min_sub {
            candidates.push((step, b1));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, cut_band) in candidates {
        let z_cut = z0 + cut_band as f32 * band;
        if !colour_discontinuity_at(&coloured, z_cut, band, min_sub) {
            continue;
        }
        let lower: Vec<[f32; 3]> = comp_pts.iter().copied().filter(|p| p[2] < z_cut).collect();
        let upper: Vec<[f32; 3]> = comp_pts.iter().copied().filter(|p| p[2] >= z_cut).collect();
        let lower_top = lower.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
        return vec![(lower, table_z), (upper, lower_top)];
    }
    whole()
}

/// Mean colour and spread (norm of per-channel std) of coloured points.
fn colour_mean_spread(cols: &[[f32; 3]]) -> Option<([f32; 3], f32)> {
    if cols.is_empty() {
        return None;
    }
    let n = cols.len() as f32;
    let mut mean = [0.0f32; 3];
    for c in cols {
        for k in 0..3 {
            mean[k] += c[k] / n;
        }
    }
    let mut var = [0.0f32; 3];
    for c in cols {
        for k in 0..3 {
            var[k] += (c[k] - mean[k]).powi(2) / n;
        }
    }
    let spread = var.iter().sum::<f32>().sqrt();
    Some((mean, spread))
}

/// True when the colour just below the cut differs from the colour just above it by more than the spread
/// of each part (the lower and the upper body). The bands are one voxel tall; no other threshold is used.
fn colour_discontinuity_at(
    coloured: &[([f32; 3], [f32; 3])],
    z_cut: f32,
    band: f32,
    min_sub: usize,
) -> bool {
    let cols_where = |pred: &dyn Fn(f32) -> bool| -> Vec<[f32; 3]> {
        coloured
            .iter()
            .filter(|(p, _)| pred(p[2]))
            .map(|(_, c)| *c)
            .collect()
    };
    let lower = cols_where(&|z| z < z_cut);
    let upper = cols_where(&|z| z >= z_cut);
    let just_below = cols_where(&|z| z >= z_cut - band && z < z_cut);
    let just_above = cols_where(&|z| z >= z_cut && z < z_cut + band);
    if lower.len() < min_sub || upper.len() < min_sub {
        return false;
    }
    let (Some((_, s_lo)), Some((_, s_up))) =
        (colour_mean_spread(&lower), colour_mean_spread(&upper))
    else {
        return false;
    };
    let (Some((b_mean, _)), Some((a_mean, _))) = (
        colour_mean_spread(&just_below),
        colour_mean_spread(&just_above),
    ) else {
        return false;
    };
    let d = (0..3)
        .map(|k| (b_mean[k] - a_mean[k]).powi(2))
        .sum::<f32>()
        .sqrt();
    d > s_lo && d > s_up
}

/// One voxel-connected component -> the bodies it holds, each with the height it rests on. First the
/// gaps and supports that separate bodies (`segment`), then the existing side-by-side, stacked and colour
/// splits on each body, measured against that body's own support.
fn segment_component(
    comp_pts: &[[f32; 3]],
    table_z: f32,
    cell: f32,
    cfg: &DepthPerceptionConfig,
    rgb_cam: Option<(&[u8], &DepthCameraSpec)>,
) -> Vec<(Vec<[f32; 3]>, f32)> {
    let min_cluster_pts = cfg.min_cluster_pts as usize;
    let colour_of = |p: [f32; 3]| rgb_cam.and_then(|(u, c)| sample_point_rgb(p, u, c));
    let sampling = segment::spacing_m(comp_pts);
    let sc = segment::Scale {
        radius: segment::link_radius_m(sampling),
        sampling,
        min_sub: (min_cluster_pts * 4).max(32),
        ceiling_z: cfg.ws_max[2],
    };
    let mut out = Vec::new();
    for (body, body_support) in segment::split_at_gaps(comp_pts, table_z, &sc, &colour_of) {
        for (rest, support) in
            segment::split_resting_on_levels(&body, body_support, &sc, &colour_of)
        {
            for h_pts in split_side_by_side_height_regimes(&rest, support, cell, min_cluster_pts) {
                for (st_pts, support_z) in split_stacked_footprint_steps(
                    &h_pts,
                    support,
                    cell,
                    min_cluster_pts,
                    &colour_of,
                ) {
                    for sub_pts in split_touching_color_plateaus(
                        &st_pts,
                        support,
                        cell,
                        min_cluster_pts,
                        rgb_cam,
                    ) {
                        if sub_pts.len() >= min_cluster_pts {
                            out.push((sub_pts, support_z));
                        }
                    }
                }
            }
        }
    }
    out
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
/// Automatically adapts table clearance and prunes isolated noise bridges when table-plane noise
/// exceeds 3 mm (`10 mm` structured-light noise resilience).
pub fn extract_foreground_clusters_rgb(
    cloud: &PointCloudSoA,
    table_z: f32,
    cfg: &DepthPerceptionConfig,
    rgb_cam: Option<(&[u8], &DepthCameraSpec)>,
) -> Vec<ObservedCluster> {
    extract_foreground_clusters_rgb_with_sigma(cloud, table_z, cfg, rgb_cam, 0.0)
}

fn extract_foreground_clusters_rgb_with_sigma(
    cloud: &PointCloudSoA,
    table_z: f32,
    cfg: &DepthPerceptionConfig,
    rgb_cam: Option<(&[u8], &DepthCameraSpec)>,
    noise_hint_m: f32,
) -> Vec<ObservedCluster> {
    let cell = (cfg.voxel_size_m * 1.40).max(0.009);
    let inv_cell = 1.0 / cell;
    let (z_cut, noise_sigma) =
        denoise::adaptive_table_cut_m(cloud, table_z, cfg.table_margin_m, noise_hint_m);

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
    if noise_sigma > 0.003 {
        denoise::prune_sparse_noise_voxels(&mut grid, 3);
    }

    let mut visited: HashMap<(i32, i32, i32), bool> = HashMap::with_capacity(grid.len());
    let mut clusters = Vec::new();
    let mut queue = VecDeque::new();
    let mut comp_pts: Vec<[f32; 3]> = Vec::new();

    // spacing_m subsamples in traversal order. Random hash iteration changed
    // the estimated rim height even for identical camera frames.
    let mut starts: Vec<_> = grid.keys().copied().collect();
    starts.sort_unstable();
    for start_key in starts {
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
        // Under noisy depth (`sigma > 2.5 mm`), small flat patches hugging `z_cut` are correlated
        // table-noise speckles rather than physical objects unless dense or rising clearly above noise.
        if noise_sigma > 0.0025 {
            let max_z = comp_pts.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
            if max_z < z_cut + 2.0 * noise_sigma
                && comp_pts.len() < (cfg.min_cluster_pts as usize) * 4
            {
                continue;
            }
        }
        for (sub_pts, support_z) in segment_component(&comp_pts, table_z, cell, cfg, rgb_cam) {
            if let Some(mut cl) = fit_oriented_cluster_with_noise(&sub_pts, support_z, noise_sigma)
            {
                // Reject background walls/fixtures wider than 45 cm across a single axis.
                if cl.half_extents[0] < 0.24
                    && cl.half_extents[1] < 0.24
                    && cl.half_extents[2] < 0.24
                {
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

/// Complete multi-view RGB-D perception pipeline: fuses calibrated depth frames, applies
/// edge-preserving bilateral denoising when depth noise exceeds 2.2 mm, subtracts live robot arm
/// capsules, estimates `table_z`, and returns foreground 3D clusters + clean point cloud.
pub fn perceive_from_depth_frames(
    frames: &[(&[f32], Option<&[u8]>, DepthCameraSpec)],
    robot_caps: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
    cloud_out: &mut PointCloudSoA,
) -> (f32, Vec<ObservedCluster>) {
    let rgbd: Vec<(&[f32], Option<&[u8]>, Option<&[u8]>, DepthCameraSpec)> =
        frames.iter().map(|(d, m, c)| (*d, *m, None, *c)).collect();
    perceive_from_rgbd_frames(&rgbd, robot_caps, cfg, cloud_out)
}

/// Unified multi-view RGB-D perception pipeline:
///   1. Estimates depth noise `sigma_m` and applies edge-preserving bilateral smoothing when noisy.
///   2. Unprojects non-robot depth points and extracts noise-adapted + RGB-segmented clusters.
///   3. Recovers transparent / missing-depth vessels from RGB contrast over `table_z` and takes every
///      one for real. A caller that sees many pictures should use `perceive_with_signs` and `doubt`.
pub fn perceive_from_rgbd_frames(
    frames: &[(&[f32], Option<&[u8]>, Option<&[u8]>, DepthCameraSpec)],
    robot_caps: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
    cloud_out: &mut PointCloudSoA,
) -> (f32, Vec<ObservedCluster>) {
    let (table_z, mut clusters, signs) = perceive_with_signs(frames, robot_caps, cfg, cloud_out);
    for h in &signs.hints {
        let half_z = h.cluster.half_extents[2];
        for z in [0.012, half_z, 2.0 * half_z - 0.004] {
            for p in &h.places {
                cloud_out.push([p[0], p[1], table_z + z]);
            }
        }
        clusters.push(h.cluster);
    }
    (table_z, in_order(clusters))
}

fn in_order(mut clusters: Vec<ObservedCluster>) -> Vec<ObservedCluster> {
    clusters.sort_by(|a, b| {
        a.centroid[0]
            .total_cmp(&b.centroid[0])
            .then_with(|| a.centroid[1].total_cmp(&b.centroid[1]))
    });
    clusters
}

/// Steps 1 and 2 above, and the signs of see-through things apart from what was measured.
pub fn perceive_with_signs(
    frames: &[(&[f32], Option<&[u8]>, Option<&[u8]>, DepthCameraSpec)],
    robot_caps: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
    cloud_out: &mut PointCloudSoA,
) -> (f32, Vec<ObservedCluster>, Signs) {
    cloud_out.clear();
    let mut max_raw_sigma = 0.0f32;
    let smoothed: Vec<Vec<f32>> = frames
        .iter()
        .map(|(depth, _, _, cam)| {
            let sigma = denoise::estimate_depth_noise_m(depth, cam.width, cam.height);
            max_raw_sigma = max_raw_sigma.max(sigma);
            denoise::bilateral_smooth_depth(depth, cam, sigma)
        })
        .collect();
    for ((_, mask, _, cam), depth) in frames.iter().zip(smoothed.iter()) {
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
    let primary_rgb = frames
        .iter()
        .find_map(|(_, _, rgb, cam)| rgb.map(|r| (r, cam)));
    let noise_hint = if max_raw_sigma > 0.0025 {
        max_raw_sigma * 0.45
    } else {
        0.0
    };
    let (z_cut, _) =
        denoise::adaptive_table_cut_m(cloud_out, table_z, cfg.table_margin_m, noise_hint);
    let clusters = extract_foreground_clusters_rgb_with_sigma(
        cloud_out,
        table_z,
        cfg,
        primary_rgb,
        noise_hint,
    );
    // Strip flat table-plane points (and sparse 1-point noise spikes when noisy) from `cloud_out`
    // now that `table_z` is extracted analytically: keeps `SparseEsdf` accurate under 10 mm noise.
    let cell = (cfg.voxel_size_m * 1.40).max(0.009);
    let inv_cell = 1.0 / cell;
    let mut occ_grid: Option<HashMap<(i32, i32, i32), usize>> = if noise_hint > 0.0025 {
        let mut g = HashMap::new();
        for i in 0..cloud_out.len() {
            if cloud_out.z[i] >= z_cut {
                let key = (
                    (cloud_out.x[i] * inv_cell).floor() as i32,
                    (cloud_out.y[i] * inv_cell).floor() as i32,
                    (cloud_out.z[i] * inv_cell).floor() as i32,
                );
                *g.entry(key).or_insert(0) += 1;
            }
        }
        Some(g)
    } else {
        None
    };
    let mut write = 0usize;
    for read in 0..cloud_out.len() {
        let z = cloud_out.z[read];
        if z < z_cut {
            continue;
        }
        if let Some(ref g) = occ_grid {
            let kx = (cloud_out.x[read] * inv_cell).floor() as i32;
            let ky = (cloud_out.y[read] * inv_cell).floor() as i32;
            let kz = (z * inv_cell).floor() as i32;
            let mut nbs = 0usize;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(&c) = g.get(&(kx + dx, ky + dy, kz + dz)) {
                            nbs += c;
                        }
                    }
                }
            }
            if nbs < 5 {
                continue;
            }
        }
        cloud_out.x[write] = cloud_out.x[read];
        cloud_out.y[write] = cloud_out.y[read];
        cloud_out.z[write] = z;
        write += 1;
    }
    let _ = &mut occ_grid;
    cloud_out.x.truncate(write);
    cloud_out.y.truncate(write);
    cloud_out.z.truncate(write);

    // Recover transparent/specular missing-depth objects when calibrated RGB is provided.
    let mut signs = Signs::default();
    for ((_, mask, rgb_opt, cam), depth) in frames.iter().zip(smoothed.iter()) {
        let Some(rgb_u8) = rgb_opt else { continue };
        signs
            .hints
            .extend(transparent::recover_transparent_from_rgbd(
                depth, rgb_u8, *mask, cam, table_z, robot_caps, cfg, &clusters,
            ));
        signs
            .bare
            .extend(transparent::bare_table(depth, cam, table_z, cfg));
    }
    (table_z, in_order(clusters), signs)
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
    pub rgb_std: f32,
    pub point_count: u32,
    pub has_rgb: u32,
    pub affordance: ClusterAffordanceC,
    /// Brightness-free colour spread (`sample_cluster_chroma_std`); 0 without RGB.
    pub chroma_std: f32,
}

/// Extract foreground clusters with rich per-cluster RGB stats and 3D concave/ridge affordances.
fn extract_rich_clusters_c(
    cloud: &PointCloudSoA,
    tz: f32,
    cfg: &DepthPerceptionConfig,
    rgb_cam: Option<(&[u8], &DepthCameraSpec)>,
) -> Vec<RgbdClusterC> {
    let cell = (cfg.voxel_size_m * 1.40).max(0.009);
    let inv_cell = 1.0 / cell;
    let (z_cut, noise_sigma) =
        denoise::adaptive_table_cut_m(cloud, tz, cfg.table_margin_m.max(0.006), 0.0);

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
    if noise_sigma > 0.0025 {
        denoise::prune_sparse_noise_voxels(&mut grid, 2);
    }

    let mut visited: HashMap<(i32, i32, i32), bool> = HashMap::with_capacity(grid.len());
    let mut out = Vec::new();
    let mut queue = VecDeque::new();
    let mut comp_pts: Vec<[f32; 3]> = Vec::new();

    // spacing_m subsamples in traversal order. Random hash iteration changed
    // the estimated rim height even for identical camera frames.
    let mut starts: Vec<_> = grid.keys().copied().collect();
    starts.sort_unstable();
    for start_key in starts {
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
        // Under noisy depth (`sigma > 2.5 mm`), small flat patches hugging `z_cut` are correlated
        // table-noise speckles rather than physical objects unless dense or rising clearly above noise.
        if noise_sigma > 0.0025 {
            let max_z = comp_pts.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
            if max_z < z_cut + 2.0 * noise_sigma
                && comp_pts.len() < (cfg.min_cluster_pts as usize) * 4
            {
                continue;
            }
        }
        for (sub_pts, support_z) in segment_component(&comp_pts, tz, cell, cfg, rgb_cam) {
            if let Some(cl) = fit_oriented_cluster_with_noise(&sub_pts, support_z, noise_sigma)
                && cl.half_extents[0] < 0.24
                && cl.half_extents[1] < 0.24
                && cl.half_extents[2] < 0.24
            {
                let (mean_rgb, rgb_std, has_rgb) = match rgb_cam
                    .and_then(|(rgb_u8, cam)| sample_cluster_rgb_stats(&sub_pts, rgb_u8, cam))
                {
                    Some((m, s)) => (m, s, 1u32),
                    None => ([0.0; 3], 0.0, 0u32),
                };
                let chroma_std = rgb_cam
                    .and_then(|(rgb_u8, cam)| sample_cluster_chroma_std(&sub_pts, rgb_u8, cam))
                    .unwrap_or(0.0);
                let affordance = analyze_cluster_affordance(&sub_pts, tz);
                out.push(RgbdClusterC {
                    centroid: cl.centroid,
                    half_extents: cl.half_extents,
                    quat_world: cl.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]),
                    mean_rgb,
                    rgb_std,
                    point_count: cl.point_count,
                    has_rgb,
                    affordance,
                    chroma_std,
                });
            }
        }
    }
    out.sort_by(|a, b| {
        a.centroid[0]
            .total_cmp(&b.centroid[0])
            .then_with(|| a.centroid[1].total_cmp(&b.centroid[1]))
    });
    out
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
    cfg.table_margin_m = cfg
        .table_margin_m
        .max(TABLE_NOISE_SIGMAS * table_noise_sigma_m(&cloud, tz));
    let clusters = extract_rich_clusters_c(&cloud, tz, &cfg, rgb_slice.map(|s| (s, &cam_spec)));
    if !out_table_z.is_null() {
        unsafe {
            *out_table_z = tz;
        }
    }
    let count = clusters.len().min(max_clusters as usize);
    for (i, cl) in clusters.iter().take(count).enumerate() {
        unsafe {
            *out_clusters.add(i) = *cl;
        }
    }
    count as i32
}

/// C-ABI multi-camera (`agentview` + `wrist_cam` + ...) 3D RGB-D fusion with live robot arm
/// capsule subtraction (`cur_arm_caps`: `n_cur_caps * 7` floats `[ax, ay, az, bx, by, bz, rad]`).
/// Eliminates single-camera 2.5D depth shadows while masking out robot fingers visible in wrist views.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fulcrum_rgbd_extract_multiview(
    depth_ptrs: *const *const f32,
    rgb_ptrs: *const *const u8,
    cams: *const DepthCameraSpec,
    n_cams: u32,
    cur_arm_caps: *const f32,
    n_cur_caps: u32,
    robot_pad_m: f32,
    ws_min: *const f32,
    ws_max: *const f32,
    voxel_size_m: f32,
    out_table_z: *mut f32,
    out_clusters: *mut RgbdClusterC,
    max_clusters: u32,
) -> i32 {
    if depth_ptrs.is_null() || cams.is_null() || out_clusters.is_null() || n_cams == 0 {
        return -1;
    }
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
    if robot_pad_m > 0.004 {
        cfg.robot_pad_m = robot_pad_m;
    }

    let mut cur_set = CapsuleSetSoA::default();
    if !cur_arm_caps.is_null() && n_cur_caps > 0 {
        let s = unsafe { std::slice::from_raw_parts(cur_arm_caps, (n_cur_caps as usize) * 7) };
        for i in 0..(n_cur_caps as usize) {
            let b = i * 7;
            cur_set.push(
                [s[b], s[b + 1], s[b + 2]],
                [s[b + 3], s[b + 4], s[b + 5]],
                s[b + 6],
            );
        }
    }

    let d_arr = unsafe { std::slice::from_raw_parts(depth_ptrs, n_cams as usize) };
    let c_arr = unsafe { std::slice::from_raw_parts(cams, n_cams as usize) };
    let r_arr = if rgb_ptrs.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(rgb_ptrs, n_cams as usize) })
    };

    let mut cloud = PointCloudSoA::default();
    let mut primary_rgb: Option<(&[u8], &DepthCameraSpec)> = None;
    for idx in 0..(n_cams as usize) {
        if d_arr[idx].is_null() {
            continue;
        }
        let cam_spec = &c_arr[idx];
        let n_px = (cam_spec.width.max(0) as usize) * (cam_spec.height.max(0) as usize);
        if n_px == 0 {
            continue;
        }
        let depth_slice = unsafe { std::slice::from_raw_parts(d_arr[idx], n_px) };
        unproject_depth_mask_robot(
            depth_slice,
            None,
            cam_spec,
            cfg.ws_min,
            cfg.ws_max,
            &cur_set,
            cfg.robot_pad_m,
            &mut cloud,
        );
        if primary_rgb.is_none()
            && let Some(rs) = r_arr
            && !rs[idx].is_null()
        {
            let rgb_slice = unsafe { std::slice::from_raw_parts(rs[idx], n_px * 3) };
            primary_rgb = Some((rgb_slice, cam_spec));
        }
    }

    let tz = estimate_table_z(&cloud, 0.008).unwrap_or(cfg.ws_min[2]);
    let clusters = extract_rich_clusters_c(&cloud, tz, &cfg, primary_rgb);
    if !out_table_z.is_null() {
        unsafe {
            *out_table_z = tz;
        }
    }
    let count = clusters.len().min(max_clusters as usize);
    for (i, cl) in clusters.iter().take(count).enumerate() {
        unsafe {
            *out_clusters.add(i) = *cl;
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
            cur_set.push(
                [s[b], s[b + 1], s[b + 2]],
                [s[b + 3], s[b + 4], s[b + 5]],
                s[b + 6],
            );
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
        q_set.push(
            [qs[b], qs[b + 1], qs[b + 2]],
            [qs[b + 3], qs[b + 4], qs[b + 5]],
            qs[b + 6],
        );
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
        assert_eq!(
            split.len(),
            2,
            "touching mug and plate must split into 2 clusters: {split:?}"
        );

        // Rebuilding hash grids for the same capture must not change grasp geometry.
        let geometry = || {
            extract_rich_clusters_c(&cloud, table_z, &cfg, None)
                .into_iter()
                .map(|c| (c.centroid, c.half_extents, c.quat_world))
                .collect::<Vec<_>>()
        };
        let original = geometry();
        assert!(!original.is_empty());
        for _ in 0..8 {
            assert_eq!(geometry(), original);
        }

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
        assert_eq!(
            basket_cl.len(),
            1,
            "concentric hollow basket must stay 1 intact cluster: {basket_cl:?}"
        );
    }

    #[test]
    fn touching_same_height_red_and_blue_cans_split_while_two_tone_mug_stays_intact() {
        let table_z = 0.0f32;
        let cfg = DepthPerceptionConfig {
            voxel_size_m: 0.007,
            ..DepthPerceptionConfig::default()
        };
        // Synthetic top-down camera at z = 0.60 looking straight down (-Z): cam_rot = diag(1, 1, 1), z_sign = -1.
        let w = 160i32;
        let h = 160i32;
        let cam = DepthCameraSpec {
            width: w,
            height: h,
            stride_px: 1,
            fx: 220.0,
            fy: 220.0,
            cx: 80.0,
            cy: 80.0,
            z_sign: -1.0,
            cam_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam_pos: [0.0, 0.0, 0.60],
        };

        // 1. Two touching 6.4 cm cans (x in [-0.064, 0.0] red, x in [0.0, +0.064] blue, same 9 cm height).
        let mut rgb_cans = vec![128u8; (w * h * 3) as usize];
        for v in 0..h {
            for u in 0..w {
                let idx = ((v * w + u) * 3) as usize;
                if u < 80 {
                    rgb_cans[idx] = 230;
                    rgb_cans[idx + 1] = 35;
                    rgb_cans[idx + 2] = 30;
                } else {
                    rgb_cans[idx] = 30;
                    rgb_cans[idx + 1] = 60;
                    rgb_cans[idx + 2] = 235;
                }
            }
        }
        let mut cans_cloud = PointCloudSoA::default();
        for &cx in &[-0.033f32, 0.033f32] {
            for ix in -5..=5 {
                for iy in -5..=5 {
                    let x = cx + ix as f32 * 0.006;
                    let y = iy as f32 * 0.006;
                    if (x - cx).hypot(y) <= 0.033 {
                        for iz in 2..=11 {
                            cans_cloud.push([x, y, iz as f32 * 0.008]);
                        }
                    }
                }
            }
        }
        let split_cans =
            extract_foreground_clusters_rgb(&cans_cloud, table_z, &cfg, Some((&rgb_cans, &cam)));
        assert_eq!(
            split_cans.len(),
            2,
            "touching same-height red and blue cans must split: {split_cans:?}"
        );

        // 2. Single 8.4 cm two-tone mug (left half yellow, right half white) must NOT split into thin crescents!
        let mut rgb_mug = vec![240u8; (w * h * 3) as usize];
        for v in 0..h {
            for u in 0..80 {
                let idx = ((v * w + u) * 3) as usize;
                rgb_mug[idx] = 240;
                rgb_mug[idx + 1] = 205;
                rgb_mug[idx + 2] = 25;
            }
        }
        let mut mug_cloud = PointCloudSoA::default();
        for k in 0..48 {
            let ang = (k as f32) * std::f32::consts::TAU / 48.0;
            for iz in 2..=12 {
                mug_cloud.push([0.042 * ang.cos(), 0.042 * ang.sin(), iz as f32 * 0.008]);
            }
        }
        let single_mug =
            extract_foreground_clusters_rgb(&mug_cloud, table_z, &cfg, Some((&rgb_mug, &cam)));
        assert_eq!(
            single_mug.len(),
            1,
            "single two-tone yellow-and-white mug must stay 1 cluster: {single_mug:?}"
        );
    }

    /// Dense points on a disc of radius `r` at height `z` (a flat top or a ring of visible surface).
    fn disc(r: f32, z: f32, n: usize) -> Vec<[f32; 3]> {
        (0..n)
            .map(|i| {
                let a = i as f32 * 2.399;
                let rr = r * ((i as f32 + 0.5) / n as f32).sqrt();
                [rr * a.cos(), rr * a.sin(), z]
            })
            .collect()
    }

    /// White below z = 0.92 (ramekin), black above (bowl).
    #[test]
    fn rim_circle_recovers_centre_of_a_partial_arc_and_rejects_a_square() {
        // Top rim: a 240-degree arc of radius 4 cm centred at (0.30, 0.10), 1 mm sampling, plus a
        // side wall point set that would bias a point centroid.
        let (cx0, cy0, r) = (0.30f32, 0.10f32, 0.04f32);
        let mut arc: Vec<[f32; 3]> = Vec::new();
        for i in 0..240 {
            let a = (i as f32) * std::f32::consts::PI * 2.0 / 360.0;
            for k in 0..3 {
                let rr = r - 0.001 * k as f32;
                arc.push([cx0 + rr * a.cos(), cy0 + rr * a.sin(), 0.90]);
            }
        }
        let [x, y] = rim_circle_centre(&arc, 0.90, r).expect("partial arc fits");
        assert!(
            (x - cx0).abs() < 0.002 && (y - cy0).abs() < 0.002,
            "centre ({x},{y})"
        );
        let mut square: Vec<[f32; 3]> = Vec::new();
        for i in 0..40 {
            for j in 0..40 {
                square.push([0.001 * i as f32, 0.001 * j as f32, 0.90]);
            }
        }
        assert!(rim_circle_centre(&square, 0.90, 0.02).is_none());
    }

    fn colour_two_tone(p: [f32; 3]) -> Option<[f32; 3]> {
        Some(if p[2] < 0.92 {
            [0.9, 0.9, 0.9]
        } else {
            [0.05, 0.05, 0.05]
        })
    }

    #[test]
    fn single_plate_with_foot_ring_and_rim_is_not_split() {
        // Foot ring (radius 0.030) under a wider rim (radius 0.055), one uniform ceramic colour.
        let mut pts = Vec::new();
        for k in 0..4 {
            pts.extend(disc(0.030, 0.901 + 0.005 * k as f32, 160));
        }
        for k in 0..4 {
            pts.extend(disc(0.055, 0.921 + 0.002 * k as f32, 160));
        }
        let plate_colour = |_: [f32; 3]| Some([0.85, 0.85, 0.82]);
        assert_eq!(
            split_stacked_footprint_steps(&pts, 0.901, 0.0196, 8, &plate_colour).len(),
            1
        );
        // Same geometry with a colour discontinuity at the step is a two-body stack.
        assert_eq!(
            split_stacked_footprint_steps(&pts, 0.901, 0.0196, 8, &colour_two_tone).len(),
            2
        );
    }

    #[test]
    fn stacked_bowl_on_ramekin_is_split_with_upper_supported_on_ramekin_top() {
        let mut pts = Vec::new();
        for k in 0..4 {
            // Ramekin: radius 0.030 from table up to 0.020 (footprint step to the bowl exceeds one cell).
            pts.extend(disc(0.030, 0.901 + 0.005 * k as f32, 160));
        }
        for k in 0..4 {
            // Bowl: radius 0.055 from ramekin top upward.
            pts.extend(disc(0.055, 0.921 + 0.010 * k as f32, 160));
        }
        let parts = split_stacked_footprint_steps(&pts, 0.901, 0.0196, 8, &colour_two_tone);
        assert_eq!(parts.len(), 2);
        let (lower, lower_support) = &parts[0];
        let (upper, upper_support) = &parts[1];
        assert_eq!(*lower_support, 0.901);
        assert!(lower.iter().all(|p| p[2] < 0.921));
        assert!(upper.iter().all(|p| p[2] >= 0.921));
        // Support is the observed top of the lower part (ramekin top at 0.916 in this scene).
        assert!((upper_support - 0.916).abs() < 1e-3);
        let up = fit_oriented_cluster(upper, *upper_support).expect("upper fits");
        // The upper object's base sits on the ramekin top rather than being completed down to the table.
        assert!(up.centroid[2] - up.half_extents[2] > 0.915);
    }

    #[test]
    fn smooth_single_object_and_flat_items_are_not_split() {
        // One object whose footprint grows gradually with height (a bowl wall) stays whole.
        let mut pts = Vec::new();
        for k in 0..12 {
            let z = 0.901 + 0.004 * k as f32;
            pts.extend(disc(0.030 + 0.0015 * k as f32, z, 80));
        }
        assert_eq!(
            split_stacked_footprint_steps(&pts, 0.901, 0.0196, 8, &|_| Some([0.6, 0.6, 0.6])).len(),
            1
        );
        // A flat item on the table: no height step at all.
        let flat = disc(0.04, 0.925, 400);
        assert_eq!(
            split_stacked_footprint_steps(&flat, 0.901, 0.0196, 8, &|_| Some([0.6, 0.6, 0.6]))
                .len(),
            1
        );
    }

    #[test]
    fn grid_nearest_neighbour_matches_brute_force() {
        // Deterministic pseudo-random points: a noisy 2.5D surface plus a few far outliers.
        let mut state = 12345u32;
        let mut rnd = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut pts: Vec<[f32; 3]> = (0..600)
            .map(|_| [rnd() * 0.3, rnd() * 0.2, 0.9 + 0.01 * rnd()])
            .collect();
        pts.extend([[2.0, 2.0, 2.0], [-1.5, 0.0, 0.4]]);
        let fast = nearest_neighbour_dists(&pts);
        for (i, a) in pts.iter().enumerate() {
            let brute = pts
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| {
                    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .fold(f32::MAX, f32::min);
            assert_eq!(fast[i], brute, "point {i}");
        }
    }

    fn make_overhead_cam(width: i32, height: i32) -> DepthCameraSpec {
        DepthCameraSpec {
            width,
            height,
            stride_px: 1,
            fx: 220.0,
            fy: 220.0,
            cx: width as f32 * 0.5,
            cy: height as f32 * 0.5,
            z_sign: -1.0,
            cam_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam_pos: [0.45, 0.0, 0.90],
        }
    }

    #[test]
    fn noisy_10mm_depth_recovers_accurate_clusters_without_ghosts() {
        let cam = make_overhead_cam(128, 96);
        let w = cam.width as usize;
        let h = cam.height as usize;
        let mut depth = vec![0.90f32; w * h];
        // Two separated tabletop objects at 0.90 - height: block (x=0.38, y=-0.09) and mug (x=0.52, y=+0.09).
        for v in 0..h {
            for u in 0..w {
                let wx = cam.cam_pos[0] + ((u as f32 - cam.cx) / cam.fx) * 0.90;
                let wy = cam.cam_pos[1] - ((v as f32 - cam.cy) / cam.fy) * 0.90;
                if (wx - 0.38).abs() <= 0.028 && (wy + 0.09).abs() <= 0.028 {
                    depth[v * w + u] = 0.84; // 6 cm tall block
                } else if (wx - 0.52).abs() <= 0.035 && (wy - 0.09).abs() <= 0.035 {
                    depth[v * w + u] = 0.82; // 8 cm tall mug
                }
            }
        }
        // Deterministic pseudo-Gaussian 10 mm depth noise (mean 0, sigma ~10 mm).
        let mut state = 0x9e37_79b9u32;
        let mut next_u = || -> f32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        for d in &mut depth {
            let sum6: f32 = (0..6).map(|_| next_u()).sum::<f32>() - 3.0;
            *d += sum6 * 0.01414;
        }
        let mut cloud = PointCloudSoA::default();
        let cfg = DepthPerceptionConfig::default();
        let (tz, clusters) = perceive_from_depth_frames(
            &[(&depth, None, cam)],
            &CapsuleSetSoA::default(),
            &cfg,
            &mut cloud,
        );
        assert!((tz - 0.0).abs() < 0.008, "table_z={tz}");
        assert_eq!(
            clusters.len(),
            2,
            "10mm noisy frame must find exactly 2 real objects without table-spike ghosts: {clusters:?}"
        );
        assert!(
            (clusters[0].centroid[0] - 0.38).abs() < 0.012
                && (clusters[1].centroid[0] - 0.52).abs() < 0.012,
            "centroids drifted under 10mm noise: {clusters:?}"
        );
        assert!(
            clusters.iter().all(|c| c.half_extents[2] < 0.055),
            "10mm noise bloated OBB heights: {clusters:?}"
        );
    }

    #[test]
    fn transparent_glass_jar_hole_discovered_from_rgbd() {
        let cam = make_overhead_cam(128, 96);
        let w = cam.width as usize;
        let h = cam.height as usize;
        let mut depth = vec![0.90f32; w * h];
        let mut rgb = vec![0u8; w * h * 3];
        for v in 0..h {
            for u in 0..w {
                let wx = cam.cam_pos[0] + ((u as f32 - cam.cx) / cam.fx) * 0.90;
                let wy = cam.cam_pos[1] - ((v as f32 - cam.cy) / cam.fy) * 0.90;
                let idx = (v * w + u) * 3;
                if (wx - 0.45).hypot(wy - 0.02) <= 0.040 {
                    // Transparent glass drops depth completely (0.0) while showing specular/tinted contrast.
                    depth[v * w + u] = 0.0;
                    rgb[idx] = 175;
                    rgb[idx + 1] = 225;
                    rgb[idx + 2] = 240;
                } else {
                    // Matte beige tabletop.
                    rgb[idx] = 185;
                    rgb[idx + 1] = 170;
                    rgb[idx + 2] = 145;
                }
            }
        }
        let mut cloud = PointCloudSoA::default();
        let cfg = DepthPerceptionConfig::default();
        let (tz, clusters) = perceive_from_rgbd_frames(
            &[(&depth, None, Some(&rgb), cam)],
            &CapsuleSetSoA::default(),
            &cfg,
            &mut cloud,
        );
        assert!((tz - 0.0).abs() < 0.006);
        assert_eq!(
            clusters.len(),
            1,
            "transparent jar with zero depth must still be discovered from RGB-D: {clusters:?}"
        );
        assert!(
            (clusters[0].centroid[0] - 0.45).hypot(clusters[0].centroid[1] - 0.02) < 0.025,
            "unexpected glass jar centroid: {:?}",
            clusters[0].centroid
        );
        assert!(
            !cloud.is_empty(),
            "ESDF cloud must protect the discovered transparent vessel"
        );
    }

    #[test]
    fn noisy_nested_bowl_in_plate_stays_separated_after_rgbd_denoising() {
        let cam = make_overhead_cam(128, 96);
        let w = cam.width as usize;
        let h = cam.height as usize;
        let mut depth = vec![0.90f32; w * h];
        let mut rgb = vec![0u8; w * h * 3];
        // Outer white ceramic plate (r = 0.09, z = 0.02, rim z = 0.035) + nested red bowl (r = 0.045, z = 0.075).
        for v in 0..h {
            for u in 0..w {
                let wx = cam.cam_pos[0] + ((u as f32 - cam.cx) / cam.fx) * 0.90;
                let wy = cam.cam_pos[1] - ((v as f32 - cam.cy) / cam.fy) * 0.90;
                let r = (wx - 0.45).hypot(wy);
                let idx = (v * w + u) * 3;
                if r <= 0.040 {
                    depth[v * w + u] = 0.825; // red bowl interior/top (z ~ 0.075)
                    rgb[idx] = 215;
                    rgb[idx + 1] = 45;
                    rgb[idx + 2] = 45;
                } else if r <= 0.075 {
                    depth[v * w + u] = 0.880; // flat white plate bed (z = 0.020)
                    rgb[idx] = 235;
                    rgb[idx + 1] = 235;
                    rgb[idx + 2] = 235;
                } else if r <= 0.092 {
                    depth[v * w + u] = 0.862; // white plate rim (z = 0.038)
                    rgb[idx] = 235;
                    rgb[idx + 1] = 235;
                    rgb[idx + 2] = 235;
                } else {
                    rgb[idx] = 170;
                    rgb[idx + 1] = 155;
                    rgb[idx + 2] = 135;
                }
            }
        }
        // Add 6 mm depth noise to plate+bowl scene.
        let mut state = 0x517c_c1b7u32;
        let mut next_u = || -> f32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        for d in &mut depth {
            let sum6: f32 = (0..6).map(|_| next_u()).sum::<f32>() - 3.0;
            *d += sum6 * 0.0085;
        }
        let mut cloud = PointCloudSoA::default();
        let cfg = DepthPerceptionConfig::default();
        let (_, clusters) = perceive_from_rgbd_frames(
            &[(&depth, None, Some(&rgb), cam)],
            &CapsuleSetSoA::default(),
            &cfg,
            &mut cloud,
        );
        assert_eq!(
            clusters.len(),
            2,
            "nested red bowl inside noisy white plate must split into 2 clusters: {clusters:?}"
        );
    }
}
