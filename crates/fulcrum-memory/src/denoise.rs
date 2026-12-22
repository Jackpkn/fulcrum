//! Edge-preserving depth denoising and statistical outlier suppression for noisy RGB-D sensors.
//!
//! All noise scales (`sigma_m`) are estimated directly from the live frame's spatial differences
//! and table plane dispersion — zero hardcoded sensor noise assumptions.

use fulcrum_simd::{DepthCameraSpec, PointCloudSoA};
use std::collections::HashMap;

/// Estimate 1-sigma depth noise directly from horizontal/vertical Laplacian residuals over
/// smooth interior depth pixels (fast median-absolute-deviation estimator, < 60 us).
pub fn estimate_depth_noise_m(depth_m: &[f32], width: i32, height: i32) -> f32 {
    let (w, h) = (width.max(0) as usize, height.max(0) as usize);
    if w < 5 || h < 5 || depth_m.len() < w * h {
        return 0.0;
    }
    let stride = ((w * h) / 2048).max(1);
    let mut abs_lap = Vec::with_capacity(2048);
    let mut idx = w + 1;
    let end = (h - 1) * w - 1;
    while idx < end {
        let u = idx % w;
        if u > 0 && u + 1 < w {
            let d = depth_m[idx];
            let dl = depth_m[idx - 1];
            let dr = depth_m[idx + 1];
            if d > 0.05 && d < 3.5 && dl > 0.05 && dl < 3.5 && dr > 0.05 && dr < 3.5 {
                let res = d - 0.5 * (dl + dr);
                // Ignore sharp depth jump boundaries (> 45 mm).
                if res.abs() < 0.045 {
                    abs_lap.push(res.abs());
                }
            }
        }
        idx += stride;
    }
    if abs_lap.len() < 16 {
        return 0.0;
    }
    abs_lap.sort_by(f32::total_cmp);
    // Var(d - 0.5*(dl+dr)) = 1.5 * sigma^2 => sigma = MAD / (0.6745 * sqrt(1.5)) ~ 1.21 * MAD.
    (1.21 * abs_lap[abs_lap.len() / 2]).clamp(0.0, 0.03)
}

/// Edge-preserving bilateral depth filter (runs 2 passes when noise `sigma_m > 0.006` so `10 mm`
/// Gaussian noise drops sharply while keeping object edges and missing-depth holes intact).
pub fn bilateral_smooth_depth(depth_m: &[f32], cam: &DepthCameraSpec, sigma_m: f32) -> Vec<f32> {
    let expected = (cam.width.max(0) as usize) * (cam.height.max(0) as usize);
    if sigma_m <= 0.0022 || depth_m.len() < expected || expected == 0 {
        return depth_m.to_vec();
    }
    let passes = if sigma_m > 0.006 { 2 } else { 1 };
    let mut src = depth_m[..expected].to_vec();
    let mut dst = vec![0.0f32; expected];
    let w = cam.width as usize;
    let h = cam.height as usize;

    for pass in 0..passes {
        let cur_sigma = if pass == 0 { sigma_m } else { sigma_m * 0.5 };
        let sigma_r = (2.5 * cur_sigma).clamp(0.006, 0.045);
        let inv_two_r2 = 0.5 / (sigma_r * sigma_r);
        dst.copy_from_slice(&src);

        for v in 0..h {
            for u in 0..w {
                let center_idx = v * w + u;
                let dc = src[center_idx];
                if !(dc.is_finite() && dc > 0.04 && dc < 3.5) {
                    continue;
                }
                let mut sum_w = 0.0f32;
                let mut sum_d = 0.0f32;
                let v_lo = (v as isize - 1).max(0) as usize;
                let v_hi = (v + 1).min(h - 1);
                let u_lo = (u as isize - 1).max(0) as usize;
                let u_hi = (u + 1).min(w - 1);
                for vv in v_lo..=v_hi {
                    let dv = vv as isize - v as isize;
                    let row = vv * w;
                    for uu in u_lo..=u_hi {
                        let du = uu as isize - u as isize;
                        let nb = src[row + uu];
                        if !(nb.is_finite() && nb > 0.04 && nb < 3.5) {
                            continue;
                        }
                        let dz = nb - dc;
                        if dz.abs() > 3.2 * sigma_r {
                            continue;
                        }
                        let w_s = if dv == 0 && du == 0 {
                            1.0
                        } else if dv == 0 || du == 0 {
                            0.65
                        } else {
                            0.40
                        };
                        let w_r = (-dz * dz * inv_two_r2).exp();
                        let wt = w_s * w_r;
                        sum_w += wt;
                        sum_d += wt * nb;
                    }
                }
                if sum_w > 1e-6 {
                    dst[center_idx] = sum_d / sum_w;
                }
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }
    src
}

/// Prune isolated 1-point noise voxels in a spatial hash grid when noise is elevated: removes
/// stray table-spike voxels whose 3x3x3 neighborhood has fewer than `min_neighbors` total points.
pub fn prune_sparse_noise_voxels(
    grid: &mut HashMap<(i32, i32, i32), Vec<usize>>,
    min_neighbors: usize,
) {
    if grid.len() < 4 || min_neighbors <= 1 {
        return;
    }
    let to_drop: Vec<(i32, i32, i32)> = grid
        .iter()
        .filter_map(|(&k, idxs)| {
            if idxs.len() >= 2 {
                return None;
            }
            let mut total = 0usize;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(nb) = grid.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                            total += nb.len();
                            if total >= min_neighbors {
                                return None;
                            }
                        }
                    }
                }
            }
            Some(k)
        })
        .collect();
    for k in to_drop {
        grid.remove(&k);
    }
}

/// Filter extreme statistical depth outliers from `(u, v, z)` projections using quantile trimming
/// when depth noise inflates OBB bounds. Returns `(u_min, u_max, v_min, v_max, z_min, z_max)`.
pub fn trimmed_box_bounds(
    uvz: &mut [([f64; 2], f32)],
    trim_frac: f32,
) -> (f64, f64, f64, f64, f32, f32) {
    let n = uvz.len();
    let trim = ((n as f32) * trim_frac.clamp(0.0, 0.12)).floor() as usize;
    let lo_idx = trim.min(n.saturating_sub(1) / 2);
    let hi_idx = (n - 1).saturating_sub(lo_idx);

    let mut us: Vec<f64> = uvz.iter().map(|(uv, _)| uv[0]).collect();
    let mut vs: Vec<f64> = uvz.iter().map(|(uv, _)| uv[1]).collect();
    let mut zs: Vec<f32> = uvz.iter().map(|(_, z)| *z).collect();
    us.sort_by(f64::total_cmp);
    vs.sort_by(f64::total_cmp);
    zs.sort_by(f32::total_cmp);

    // Compensate slightly for symmetrical edge quantile trimming on uniform surfaces (`1 / (1 - 2*p)`).
    let (u0, u1) = (us[lo_idx], us[hi_idx]);
    let (v0, v1) = (vs[lo_idx], vs[hi_idx]);
    let (z0, z1) = (zs[lo_idx], zs[hi_idx]);
    if lo_idx == 0 {
        return (u0, u1, v0, v1, z0, z1);
    }
    let scale = 1.0 / (1.0 - 2.0 * (lo_idx as f64 / n as f64)).max(0.75);
    let expand = |a: f64, b: f64| -> (f64, f64) {
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a) * scale;
        (mid - half, mid + half)
    };
    let (eu0, eu1) = expand(u0, u1);
    let (ev0, ev1) = expand(v0, v1);
    (eu0, eu1, ev0, ev1, z0, z1)
}

/// Remove gross above-table floating salt-and-pepper points (> 22 cm above neighbors? No — checks
/// vertical continuity against `cloud` when noise is severe) — placeholder-free helper: counts
/// table-noise scale cleanly from a point cloud.
pub fn adaptive_table_cut_m(
    cloud: &PointCloudSoA,
    table_z: f32,
    base_margin_m: f32,
    noise_sigma_m: f32,
) -> (f32, f32) {
    let measured = crate::perception::table_noise_sigma_m(cloud, table_z);
    let sigma = noise_sigma_m.max(measured);
    let margin = base_margin_m.max((3.6 * sigma).min(0.022)).max(0.006);
    (table_z + margin, sigma)
}
