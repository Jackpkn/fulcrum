//! Transparent & missing-depth object discovery from calibrated RGB-D frames.
//!
//! Structured-light / stereo RGB-D cameras drop depth (`d <= 0` or `NaN`) or refract deep below
//! the table when viewing glass, clear plastic, or glossy bottles. This module discovers those
//! missing-depth objects directly from RGB contrast against valid surrounding table pixels,
//! ray-intersects them with the calibrated support plane `z = table_z`, and populates both
//! `ObservedCluster`s and protective ESDF surface points so the arm never collides blindly.

use crate::ObservedCluster;
use crate::perception::{DepthPerceptionConfig, fit_oriented_cluster};
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA};
use std::collections::VecDeque;

#[inline]
fn rgb_at(rgb: &[u8], idx: usize) -> [f32; 3] {
    let off = idx * 3;
    [
        rgb[off] as f32 / 255.0,
        rgb[off + 1] as f32 / 255.0,
        rgb[off + 2] as f32 / 255.0,
    ]
}

#[inline]
fn color_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Unproject pixel `(u, v)` ray into world origin + normalized world ray direction.
#[inline]
fn pixel_ray_world(u: usize, v: usize, cam: &DepthCameraSpec) -> ([f32; 3], [f32; 3]) {
    let y_sign = if cam.z_sign < 0.0 { -1.0f32 } else { 1.0f32 };
    let dx = (u as f32 - cam.cx) / cam.fx.max(1e-6);
    let dy = y_sign * (v as f32 - cam.cy) / cam.fy.max(1e-6);
    let dz = cam.z_sign;
    let r = cam.cam_rot;
    let wx = r[0] * dx + r[1] * dy + r[2] * dz;
    let wy = r[3] * dx + r[4] * dy + r[5] * dz;
    let wz = r[6] * dx + r[7] * dy + r[8] * dz;
    let inv = 1.0 / (wx * wx + wy * wy + wz * wz).sqrt().max(1e-6);
    (cam.cam_pos, [wx * inv, wy * inv, wz * inv])
}

/// Intersect ray `(orig, dir)` with horizontal plane `z = plane_z`.
#[inline]
fn intersect_plane_z(orig: [f32; 3], dir: [f32; 3], plane_z: f32) -> Option<[f32; 3]> {
    if dir[2].abs() < 1e-4 {
        return None;
    }
    let t = (plane_z - orig[2]) / dir[2];
    if t <= 0.05 || t > 3.5 {
        return None;
    }
    Some([orig[0] + t * dir[0], orig[1] + t * dir[1], plane_z])
}

fn point_capsule_distance(p: [f32; 3], a: [f32; 3], b: [f32; 3], r: f32) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab2 > 1e-12 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = ap[0] - t * ab[0];
    let dy = ap[1] - t * ab[1];
    let dz = ap[2] - t * ab[2];
    (dx * dx + dy * dy + dz * dz).sqrt() - r
}

fn near_robot(p: [f32; 3], robot_caps: &CapsuleSetSoA, pad: f32) -> bool {
    for c in 0..robot_caps.len() {
        let d = point_capsule_distance(
            p,
            [robot_caps.ax[c], robot_caps.ay[c], robot_caps.az[c]],
            [robot_caps.bx[c], robot_caps.by[c], robot_caps.bz[c]],
            robot_caps.rad[c] + pad,
        );
        if d <= 0.0 {
            return true;
        }
    }
    false
}

/// Estimate median RGB and robust spread of valid table-plane pixels inside `[ws_min..ws_max]`.
fn table_rgb_baseline(
    depth_m: &[f32],
    rgb_u8: &[u8],
    cam: &DepthCameraSpec,
    table_z: f32,
    cfg: &DepthPerceptionConfig,
) -> Option<([f32; 3], f32)> {
    let w = cam.width.max(0) as usize;
    let h = cam.height.max(0) as usize;
    if w == 0 || h == 0 || depth_m.len() < w * h || rgb_u8.len() < w * h * 3 {
        return None;
    }
    let step = cam.stride_px.max(1) as usize;
    let mut rs = Vec::with_capacity(512);
    let mut gs = Vec::with_capacity(512);
    let mut bs = Vec::with_capacity(512);
    for v in (0..h).step_by(step) {
        for u in (0..w).step_by(step) {
            let idx = v * w + u;
            let d = depth_m[idx];
            if !(d.is_finite() && d > 0.04 && d < 3.5) {
                continue;
            }
            let (orig, dir) = pixel_ray_world(u, v, cam);
            let dz = (dir[0] * cam.cam_rot[2] + dir[1] * cam.cam_rot[5] + dir[2] * cam.cam_rot[8])
                .abs()
                .max(0.1);
            // Only unproject along camera optical axis depth (`t = d / cos`).
            let scale = d / dz;
            let pw = [
                orig[0] + dir[0] * scale,
                orig[1] + dir[1] * scale,
                orig[2] + dir[2] * scale,
            ];
            if pw[0] < cfg.ws_min[0]
                || pw[0] > cfg.ws_max[0]
                || pw[1] < cfg.ws_min[1]
                || pw[1] > cfg.ws_max[1]
                || (pw[2] - table_z).abs() > 0.015
            {
                continue;
            }
            let c = rgb_at(rgb_u8, idx);
            rs.push(c[0]);
            gs.push(c[1]);
            bs.push(c[2]);
        }
    }
    if rs.len() < 12 {
        return None;
    }
    let mut med = [0.0f32; 3];
    for (k, ch) in [&mut rs, &mut gs, &mut bs].into_iter().enumerate() {
        ch.sort_by(f32::total_cmp);
        med[k] = ch[ch.len() / 2];
    }
    let mut devs: Vec<f32> = (0..rs.len())
        .map(|i| color_dist([rs[i], gs[i], bs[i]], med))
        .collect();
    devs.sort_by(f32::total_cmp);
    Some((med, (1.4826 * devs[devs.len() / 2]).clamp(0.015, 0.25)))
}

/// Discover transparent or specular objects whose depth pixels dropped out (`d <= 0.04` / `NaN`)
/// or refracted below the table plane, appending protective surface points into `cloud_out` so
/// `SparseEsdf` protects them during collision checking.
pub fn recover_transparent_from_rgbd(
    depth_m: &[f32],
    rgb_u8: &[u8],
    mask_u8: Option<&[u8]>,
    cam: &DepthCameraSpec,
    table_z: f32,
    robot_caps: &CapsuleSetSoA,
    cfg: &DepthPerceptionConfig,
    existing_clusters: &[ObservedCluster],
    cloud_out: &mut PointCloudSoA,
) -> Vec<ObservedCluster> {
    let w = cam.width.max(0) as usize;
    let h = cam.height.max(0) as usize;
    if w == 0 || h == 0 || depth_m.len() < w * h || rgb_u8.len() < w * h * 3 {
        return Vec::new();
    }
    let Some((table_rgb, table_sigma)) = table_rgb_baseline(depth_m, rgb_u8, cam, table_z, cfg)
    else {
        return Vec::new();
    };
    let contrast_thresh = (3.4 * table_sigma).clamp(0.075, 0.26);
    let mut candidate_pts: Vec<Option<([f32; 3], [f32; 3])>> = vec![None; w * h];

    for v in 0..h {
        for u in 0..w {
            let idx = v * w + u;
            if mask_u8.is_some_and(|m| m.len() >= w * h && m[idx] == 0) {
                continue;
            }
            let d = depth_m[idx];
            let (orig, dir) = pixel_ray_world(u, v, cam);
            // Missing/zero depth hole OR refracted spike deeper than `table_z - 0.015`.
            let is_hole = !(d.is_finite() && d > 0.04 && d < 3.5);
            let is_refracted_below = if !is_hole {
                let cos_opt =
                    (dir[0] * cam.cam_rot[2] + dir[1] * cam.cam_rot[5] + dir[2] * cam.cam_rot[8])
                        .abs()
                        .max(0.1);
                let z_hit = orig[2] + dir[2] * (d / cos_opt);
                z_hit < table_z - 0.015
            } else {
                false
            };
            if !is_hole && !is_refracted_below {
                continue;
            }
            let Some(p_table) = intersect_plane_z(orig, dir, table_z + 0.008) else {
                continue;
            };
            if p_table[0] < cfg.ws_min[0]
                || p_table[0] > cfg.ws_max[0]
                || p_table[1] < cfg.ws_min[1]
                || p_table[1] > cfg.ws_max[1]
            {
                continue;
            }
            if near_robot(p_table, robot_caps, cfg.robot_pad_m) {
                continue;
            }
            let c = rgb_at(rgb_u8, idx);
            let edge = if u + 1 < w && v + 1 < h {
                color_dist(c, rgb_at(rgb_u8, idx + 1)).max(color_dist(c, rgb_at(rgb_u8, idx + w)))
            } else {
                0.0
            };
            if color_dist(c, table_rgb) >= contrast_thresh || edge >= 0.55 * contrast_thresh {
                candidate_pts[idx] = Some((p_table, c));
            }
        }
    }

    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let mut recovered = Vec::new();
    let min_px = (cfg.min_cluster_pts as usize).max(6);

    for start in 0..(w * h) {
        if visited[start] || candidate_pts[start].is_none() {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut pts = Vec::new();
        let mut rgb_sum = [0.0f32; 3];
        while let Some(idx) = queue.pop_front() {
            if let Some((pw, c)) = candidate_pts[idx] {
                pts.push(pw);
                rgb_sum[0] += c[0];
                rgb_sum[1] += c[1];
                rgb_sum[2] += c[2];
            }
            let (u, v) = ((idx % w) as isize, (idx / w) as isize);
            for dv in -2..=2 {
                let nv = v + dv;
                if nv < 0 || nv >= h as isize {
                    continue;
                }
                for du in -2..=2 {
                    let nu = u + du;
                    if nu < 0 || nu >= w as isize {
                        continue;
                    }
                    let nidx = (nv as usize) * w + (nu as usize);
                    if !visited[nidx] && candidate_pts[nidx].is_some() {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                }
            }
        }
        if pts.len() < min_px {
            continue;
        }
        let Some(mut cl) = fit_oriented_cluster(&pts, table_z) else {
            continue;
        };
        if cl.half_extents[0] > 0.22 || cl.half_extents[1] > 0.22 {
            continue;
        }
        // Estimate vertical height of the transparent vessel from its footprint aspect ratio when
        // depth dropped out completely (`hz = 0.008` flat projection -> expand to vessel height).
        let rad = cl.half_extents[0].max(cl.half_extents[1]).max(0.018);
        let est_hz = (rad * 1.15).clamp(0.025, 0.075);
        cl.half_extents[2] = cl.half_extents[2].max(est_hz);
        cl.centroid[2] = table_z + cl.half_extents[2];

        // Skip if an existing opaque cluster already explains this region.
        let overlaps_existing = existing_clusters.iter().any(|e| {
            (e.centroid[0] - cl.centroid[0]).abs() < e.half_extents[0] + cl.half_extents[0] * 0.5
                && (e.centroid[1] - cl.centroid[1]).abs()
                    < e.half_extents[1] + cl.half_extents[1] * 0.5
        });
        if overlaps_existing {
            continue;
        }

        let inv_n = 1.0 / (pts.len() as f32);
        cl.mean_rgb = Some([rgb_sum[0] * inv_n, rgb_sum[1] * inv_n, rgb_sum[2] * inv_n]);

        // Stamp lower/mid/rim boundary points into `cloud_out` so `SparseEsdf` protects the vessel.
        for p in &pts {
            cloud_out.push([p[0], p[1], table_z + 0.012]);
            cloud_out.push([p[0], p[1], table_z + cl.half_extents[2]]);
            cloud_out.push([p[0], p[1], table_z + 2.0 * cl.half_extents[2] - 0.004]);
        }
        recovered.push(cl);
    }
    recovered
}
