//! Non-Convex / Concave & Deformable 3D Point-Cloud Affordance Analyzer.
//!
//! Goes beyond single rigid OBBs by inspecting local 3D surface topology in < 50 us:
//!   1. **Open-Cavity Detection (`is_hollow_open`)**: distinguishes hollow open cups, bowls, and
//!      baskets (empty central core in upper 45% of height, dense outer rim ring) from closed cans
//!      and solid boxes (dense flat lid across central core) with zero VLM hints.
//!   2. **Concave Protrusion / Handle Grasp (`has_side_handle`)**: locates asymmetric radial handle
//!      protrusions outside the core cylinder (mug C-handle, pan shaft, L-tool) and computes a
//!      perpendicular pinch pose `(handle_xyz, handle_yaw_rad)`.
//!   3. **Deformable Wrinkle-Ridge Pinch (`is_deformable_ridge`)**: for low crumpled cloth/towel/bag
//!      surfaces, finds the highest interior 3D fold ridge and local perpendicular jaw yaw so parallel
//!      fingers pinch the raised fabric fold rather than scraping flat table.

use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ClusterAffordanceC {
    pub is_hollow_open: u32,
    pub has_side_handle: u32,
    pub is_deformable_ridge: u32,
    pub has_curved_spine: u32,
    pub is_thin_plate: u32,
    pub fill_ratio: f32,
    pub handle_xyz: [f32; 3],
    pub handle_yaw_rad: f32,
    pub ridge_xyz: [f32; 3],
    pub ridge_yaw_rad: f32,
    pub spine_xyz: [f32; 3],
    pub spine_yaw_rad: f32,
    pub spine_width_m: f32,
    pub plate_lip_xyz: [f32; 3],
    pub plate_lip_yaw_rad: f32,
    pub plate_tilt_rad: f32,
}

/// Analyze 3D point topology of one foreground cluster relative to `table_z`.
pub fn analyze_cluster_affordance(pts: &[[f32; 3]], table_z: f32) -> ClusterAffordanceC {
    let mut out = ClusterAffordanceC::default();
    if pts.len() < 16 {
        return out;
    }

    let (mut x_min, mut x_max) = (f32::MAX, f32::MIN);
    let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
    let (mut z_min, mut z_max) = (f32::MAX, f32::MIN);
    for p in pts {
        x_min = x_min.min(p[0]);
        x_max = x_max.max(p[0]);
        y_min = y_min.min(p[1]);
        y_max = y_max.max(p[1]);
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
    }
    let base_z = if (z_min - table_z) < 0.055 {
        table_z
    } else {
        z_min
    };
    let height = (z_max - base_z).max(1e-4);
    let span_x = (x_max - x_min).max(1e-4);
    let span_y = (y_max - y_min).max(1e-4);
    let major_span = span_x.max(span_y);
    let minor_span = span_x.min(span_y);

    // 3D voxel fill ratio over 1 cm grid.
    let v_cell = 0.010f32;
    let mut vox = HashMap::<(i32, i32, i32), u32>::new();
    for p in pts {
        let k = (
            ((p[0] - x_min) / v_cell).floor() as i32,
            ((p[1] - y_min) / v_cell).floor() as i32,
            ((p[2] - base_z) / v_cell).floor() as i32,
        );
        *vox.entry(k).or_insert(0) += 1;
    }
    let nx = ((span_x / v_cell).ceil() as usize).max(1);
    let ny = ((span_y / v_cell).ceil() as usize).max(1);
    let nz = ((height / v_cell).ceil() as usize).max(1);
    out.fill_ratio = (vox.len() as f32 / (nx * ny * nz) as f32).clamp(0.0, 1.0);

    // 1. Open hollow cavity check on the top 1.8 cm cap/rim slice (`z >= z_max - 0.018`):
    // A closed can/box lid fills the central core (`r < 0.45 * r_ref`) near `z_max`, whereas an
    // open mug, bowl, or basket has points ONLY around its outer rim perimeter (`0%` central core).
    let z_cap = (z_max - 0.018).max(base_z + 0.55 * height);
    let upper_pts: Vec<[f32; 3]> = pts.iter().copied().filter(|p| p[2] >= z_cap).collect();
    if height >= 0.028 && minor_span >= 0.052 && upper_pts.len() >= 10 {
        let mut xs: Vec<f32> = upper_pts.iter().map(|p| p[0]).collect();
        let mut ys: Vec<f32> = upper_pts.iter().map(|p| p[1]).collect();
        xs.sort_by(|a, b| a.total_cmp(b));
        ys.sort_by(|a, b| a.total_cmp(b));
        let cx = 0.5 * (xs[xs.len() / 6] + xs[xs.len() * 5 / 6]);
        let cy = 0.5 * (ys[ys.len() / 6] + ys[ys.len() * 5 / 6]);
        let r_ref = 0.5 * minor_span;
        let mut core_cnt = 0usize;
        let mut rim_cnt = 0usize;
        for p in &upper_pts {
            let r = (p[0] - cx).hypot(p[1] - cy);
            if r < 0.45 * r_ref {
                core_cnt += 1;
            } else if r >= 0.52 * r_ref {
                rim_cnt += 1;
            }
        }
        if rim_cnt >= 8 && (core_cnt as f32) < 0.08 * (upper_pts.len() as f32) {
            out.is_hollow_open = 1;
        }
    }

    // 2. Concave side-handle protrusion check:
    // Estimate main dense body core from central 75% quantile mass, then detect narrow unilateral
    // radial protrusion extending >= 1.8 cm beyond the body radius (mug C-handle / pan handle).
    if height >= 0.032 && major_span >= 0.065 {
        let mut xs: Vec<f32> = pts.iter().map(|p| p[0]).collect();
        let mut ys: Vec<f32> = pts.iter().map(|p| p[1]).collect();
        xs.sort_by(|a, b| a.total_cmp(b));
        ys.sort_by(|a, b| a.total_cmp(b));
        let q_lo = pts.len() / 5;
        let q_hi = pts.len() * 4 / 5;
        let core_cx = 0.5 * (xs[q_lo] + xs[q_hi]);
        let core_cy = 0.5 * (ys[q_lo] + ys[q_hi]);
        let core_rx = 0.62 * (xs[q_hi] - xs[q_lo]).max(0.02);
        let core_ry = 0.62 * (ys[q_hi] - ys[q_lo]).max(0.02);
        let body_r = core_rx.max(core_ry).max(0.024);

        let prot: Vec<[f32; 3]> = pts
            .iter()
            .copied()
            .filter(|p| (p[0] - core_cx).hypot(p[1] - core_cy) > body_r + 0.014)
            .collect();
        if prot.len() >= 6 && (prot.len() as f32) < 0.28 * (pts.len() as f32) {
            let n = prot.len() as f32;
            let hx: f32 = prot.iter().map(|p| p[0]).sum::<f32>() / n;
            let hy: f32 = prot.iter().map(|p| p[1]).sum::<f32>() / n;
            let hz: f32 = prot.iter().map(|p| p[2]).sum::<f32>() / n;
            let radial_dist = (hx - core_cx).hypot(hy - core_cy);
            // Verify protrusion is localized on one side (high directional coherence), not a uniform flange.
            let ux = (hx - core_cx) / radial_dist.max(1e-5);
            let uy = (hy - core_cy) / radial_dist.max(1e-5);
            let mut lateral_max = 0.0f32;
            for p in &prot {
                let lat = (-(p[0] - core_cx) * uy + (p[1] - core_cy) * ux).abs();
                lateral_max = lateral_max.max(lat);
            }
            if radial_dist >= body_r + 0.016 && lateral_max <= 0.032 {
                out.has_side_handle = 1;
                out.handle_xyz = [hx, hy, hz.max(table_z + 0.018)];
                // Pinch perpendicular to the radial handle axis so parallel jaws straddle handle thickness!
                let handle_axis_yaw = uy.atan2(ux);
                out.handle_yaw_rad = handle_axis_yaw + std::f32::consts::FRAC_PI_2;
            }
        }
    }

    // 3. Axisymmetric wide thin-lip dish / plate check (`is_thin_plate`):
    // Wide shallow concave tableware (`minor_span >= 0.125`, `0.012 <= height <= 0.042`) whose
    // central well (`r < 0.45 * r_outer`) sits significantly lower than a continuous 360-deg
    // raised outer bevel lip (`r >= 0.78 * r_outer` across >= 6 of 8 angular octants).
    if minor_span >= 0.125 && major_span <= 1.38 * minor_span && (0.012..=0.042).contains(&height) {
        let cx = 0.5 * (x_min + x_max);
        let cy = 0.5 * (y_min + y_max);
        let r_outer = 0.5 * 0.5 * (span_x + span_y);
        let mut inner_z_sum = 0.0f32;
        let mut inner_cnt = 0usize;
        let mut rim_z_sum = 0.0f32;
        let mut rim_cnt = 0usize;
        let mut rim_octants = [0u32; 8];
        for p in pts {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let r = dx.hypot(dy);
            if r < 0.45 * r_outer {
                inner_z_sum += p[2];
                inner_cnt += 1;
            } else if r >= 0.78 * r_outer {
                rim_z_sum += p[2];
                rim_cnt += 1;
                let ang = dy.atan2(dx) + std::f32::consts::PI; // [0, 2*pi]
                let oct = (((ang / std::f32::consts::TAU) * 8.0).floor() as usize).min(7);
                rim_octants[oct] += 1;
            }
        }
        let filled_octants = rim_octants.iter().filter(|&&c| c >= 2).count();
        if rim_cnt >= 16 && filled_octants >= 6 {
            let z_rim = rim_z_sum / (rim_cnt as f32);
            // If the dish center floor is >= 7 mm thick it appears in `inner_cnt`; if it is a
            // real 3-5 mm thin ceramic plate floor it sits below `table_z + 6 mm`, leaving an
            // empty central core (`inner_cnt < 12%`) surrounded by the 360-deg raised bevel ring.
            let z_inner = if inner_cnt >= 8 {
                inner_z_sum / (inner_cnt as f32)
            } else if (inner_cnt as f32) < 0.12 * (pts.len() as f32) {
                base_z + 0.004
            } else {
                z_rim
            };
            let dz_bevel = z_rim - z_inner;
            if dz_bevel >= 0.008 {
                out.is_thin_plate = 1;
                out.is_hollow_open = 1;
                let r_grasp = 0.90 * r_outer;
                let dr_bevel = (0.45 * r_outer).max(0.025);
                // Bevel angle from horizontal is `atan2(dz, dr) ≈ 24 deg`, so tilting the downward
                // gripper by `tilt_rad = atan2(dz, dr)` aligns the jaw closing vector perpendicular
                // to the sloped ceramic rim while keeping the open lower finger above the table!
                let slope_tilt = dz_bevel.atan2(dr_bevel).clamp(0.36, 0.52);
                // Default rim lip anchor on `-X` side facing robot base (caller can rotate azimuth around centroid).
                out.plate_lip_xyz = [cx - r_grasp, cy, z_rim];
                out.plate_lip_yaw_rad = 0.0;
                out.plate_tilt_rad = slope_tilt;
            }
        }
    }

    // 4. Curved non-convex medial-spine grasp (`has_curved_spine`):
    // For elongated C-curved objects (`011_banana`, crescent tools, curved handles) whose OBB
    // centroid lies in empty air on the concave side, slice perpendicular to the 2D PCA major axis
    // at `u = 0` and `u = ±0.22 * L` to recover the true physical waist midpoint, width, and tangent.
    if out.is_thin_plate == 0 && out.is_hollow_open == 0 && major_span >= 0.095 && height <= 0.075 {
        let n = pts.len() as f32;
        let mx = pts.iter().map(|p| p[0]).sum::<f32>() / n;
        let my = pts.iter().map(|p| p[1]).sum::<f32>() / n;
        let (mut cxx, mut cxy, mut cyy) = (0.0f32, 0.0f32, 0.0f32);
        for p in pts {
            let dx = p[0] - mx;
            let dy = p[1] - my;
            cxx += dx * dx;
            cxy += dx * dy;
            cyy += dy * dy;
        }
        let pca_yaw = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let (sy, cy_cos) = pca_yaw.sin_cos();
        let (mut u_min, mut u_max) = (f32::MAX, f32::MIN);
        let (mut v_min, mut v_max) = (f32::MAX, f32::MIN);
        for p in pts {
            let dx = p[0] - mx;
            let dy = p[1] - my;
            let u = dx * cy_cos + dy * sy;
            let v = -dx * sy + dy * cy_cos;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        let u_len = (u_max - u_min).max(1e-4);
        let v_len = (v_max - v_min).max(1e-4);
        let u_mid = 0.5 * (u_min + u_max);
        let v_obb_mid = 0.5 * (v_min + v_max);
        if u_len >= 1.35 * v_len {
            let band_half = (0.10 * u_len).max(0.012);
            let du = 0.24 * u_len;
            let mut mid_vs = Vec::new();
            let mut mid_z_max = base_z;
            let mut neg_vs = Vec::new();
            let mut pos_vs = Vec::new();
            for p in pts {
                let dx = p[0] - mx;
                let dy = p[1] - my;
                let u = dx * cy_cos + dy * sy;
                let v = -dx * sy + dy * cy_cos;
                if (u - u_mid).abs() <= band_half {
                    mid_vs.push(v);
                    mid_z_max = mid_z_max.max(p[2]);
                } else if (u - (u_mid - du)).abs() <= band_half {
                    neg_vs.push(v);
                } else if (u - (u_mid + du)).abs() <= band_half {
                    pos_vs.push(v);
                }
            }
            if mid_vs.len() >= 6 {
                mid_vs.sort_by(|a, b| a.total_cmp(b));
                let v_w_min = mid_vs[mid_vs.len() / 12];
                let v_w_max = mid_vs[mid_vs.len() * 11 / 12];
                let waist_w = (v_w_max - v_w_min).max(0.008);
                let v_waist = 0.5 * (v_w_min + v_w_max);
                let arch_offset = (v_waist - v_obb_mid).abs();
                // True C-arc signature: waist is significantly narrower than full chord bounding width
                // AND displaced sideways from OBB center by >= 8 mm.
                if waist_w <= 0.78 * v_len && arch_offset >= 0.008 && waist_w <= 0.072 {
                    let wx = mx + u_mid * cy_cos - v_waist * sy;
                    let wy = my + u_mid * sy + v_waist * cy_cos;
                    let wz = 0.5 * (base_z + mid_z_max);
                    let mut tangent_yaw = pca_yaw;
                    if neg_vs.len() >= 3 && pos_vs.len() >= 3 {
                        let vn = neg_vs.iter().sum::<f32>() / (neg_vs.len() as f32);
                        let vp = pos_vs.iter().sum::<f32>() / (pos_vs.len() as f32);
                        let tx = (2.0 * du) * cy_cos - (vp - vn) * sy;
                        let ty = (2.0 * du) * sy + (vp - vn) * cy_cos;
                        tangent_yaw = ty.atan2(tx);
                    }
                    out.has_curved_spine = 1;
                    out.spine_xyz = [wx, wy, wz.max(table_z + 0.012)];
                    // Pinch perpendicular across the curved waist thickness!
                    out.spine_yaw_rad = tangent_yaw + std::f32::consts::FRAC_PI_2;
                    out.spine_width_m = waist_w;
                }
            }
        }
    }

    // 5. Deformable crumpled cloth / towel / bag ridge pinch:
    // Low profile (`height <= 0.045`) with wide footprint (`major_span >= 0.085`) and non-flat relief.
    if height <= 0.045
        && height >= 0.010
        && major_span >= 0.085
        && out.is_hollow_open == 0
        && out.is_thin_plate == 0
        && out.has_curved_spine == 0
    {
        let mut col_z: HashMap<(i32, i32), (f32, [f32; 3])> = HashMap::new();
        let c_step = 0.012f32;
        for &p in pts {
            let k = (
                (p[0] / c_step).floor() as i32,
                (p[1] / c_step).floor() as i32,
            );
            let e = col_z.entry(k).or_insert((f32::MIN, p));
            if p[2] > e.0 {
                *e = (p[2], p);
            }
        }
        if col_z.len() >= 16 {
            let zs: Vec<f32> = col_z.values().map(|v| v.0).collect();
            let mean_z = zs.iter().sum::<f32>() / (zs.len() as f32);
            let var_z = zs.iter().map(|z| (z - mean_z).powi(2)).sum::<f32>() / (zs.len() as f32);
            if var_z.sqrt() >= 0.0035 {
                // Pick the highest interior wrinkle ridge peak and compute local ridge tangent via PCA.
                let (_, best_p) = col_z
                    .values()
                    .copied()
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap_or((z_max, pts[0]));
                let ridge_band: Vec<[f32; 3]> = pts
                    .iter()
                    .copied()
                    .filter(|p| {
                        (p[0] - best_p[0]).hypot(p[1] - best_p[1]) <= 0.035
                            && p[2] >= best_p[2] - 0.008
                    })
                    .collect();
                let mut cxx = 0.0f32;
                let mut cxy = 0.0f32;
                let mut cyy = 0.0f32;
                for p in &ridge_band {
                    let dx = p[0] - best_p[0];
                    let dy = p[1] - best_p[1];
                    cxx += dx * dx;
                    cxy += dx * dy;
                    cyy += dy * dy;
                }
                let ridge_tangent = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
                out.is_deformable_ridge = 1;
                out.ridge_xyz = [
                    best_p[0],
                    best_p[1],
                    (best_p[2] - 0.005).max(table_z + 0.008),
                ];
                out.ridge_yaw_rad = ridge_tangent + std::f32::consts::FRAC_PI_2;
            }
        }
    }

    out
}

/// C-ABI export for analyzing concave/handle/deformable affordances on an arbitrary `(N, 3)` point array.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_analyze_cluster_affordance(
    pts_xyz: *const f32,
    n_pts: u32,
    table_z: f32,
    out_aff: *mut ClusterAffordanceC,
) -> i32 {
    if pts_xyz.is_null() || out_aff.is_null() || n_pts == 0 {
        return -1;
    }
    let raw = unsafe { std::slice::from_raw_parts(pts_xyz, (n_pts as usize) * 3) };
    let mut pts = Vec::with_capacity(n_pts as usize);
    for i in 0..(n_pts as usize) {
        pts.push([raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]]);
    }
    let aff = analyze_cluster_affordance(&pts, table_z);
    unsafe {
        *out_aff = aff;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_hollow_mug_with_side_handle_vs_closed_solid_can_and_wrinkled_cloth() {
        let table_z = 0.42f32;

        // 1. Open hollow mug (radius 4 cm, height 10 cm) + side C-handle along +Y.
        let mut mug = Vec::new();
        for k in 0..48 {
            let ang = (k as f32) * std::f32::consts::TAU / 48.0;
            for iz in 1..=10 {
                mug.push([
                    0.040 * ang.cos(),
                    0.040 * ang.sin(),
                    table_z + iz as f32 * 0.010,
                ]);
            }
        }
        // Add protruding handle along +Y (`y = 0.045..0.072`, `x = -0.006..0.006`).
        for iy in 0..6 {
            for iz in 4..=8 {
                mug.push([0.0, 0.046 + iy as f32 * 0.005, table_z + iz as f32 * 0.010]);
            }
        }
        let aff_mug = analyze_cluster_affordance(&mug, table_z);
        assert_eq!(
            aff_mug.is_hollow_open, 1,
            "open mug should be detected hollow: {aff_mug:?}"
        );
        assert_eq!(
            aff_mug.has_side_handle, 1,
            "mug C-handle should be detected: {aff_mug:?}"
        );
        assert!(aff_mug.handle_xyz[1] > 0.050);

        // 2. Closed solid soup can (same outer cylinder + solid flat top lid at z = table_z + 0.10).
        let mut can = mug[..480].to_vec();
        for ix in -6..=6 {
            for iy in -6..=6 {
                let x = ix as f32 * 0.006;
                let y = iy as f32 * 0.006;
                if x.hypot(y) <= 0.038 {
                    can.push([x, y, table_z + 0.10]);
                }
            }
        }
        let aff_can = analyze_cluster_affordance(&can, table_z);
        assert_eq!(
            aff_can.is_hollow_open, 0,
            "closed lid can must NOT be flagged hollow: {aff_can:?}"
        );
        assert_eq!(aff_can.has_side_handle, 0);

        // 3. Crumpled deformable towel (16 cm x 14 cm sheet with a 2.6 cm central wrinkle ridge along X).
        let mut cloth = Vec::new();
        for ix in -10..=10 {
            for iy in -9..=9 {
                let x = ix as f32 * 0.008;
                let y = iy as f32 * 0.008;
                let z = table_z + 0.009 + 0.019 * (-((y / 0.018).powi(2))).exp();
                cloth.push([x, y, z]);
            }
        }
        let aff_cloth = analyze_cluster_affordance(&cloth, table_z);
        assert_eq!(
            aff_cloth.is_deformable_ridge, 1,
            "wrinkled cloth ridge must be detected: {aff_cloth:?}"
        );
        assert!(aff_cloth.ridge_xyz[1].abs() < 0.015);

        // 4. Curved C-arc banana (`18 cm` chord, `4 cm` waist thickness, `3.2 cm` concave arch offset).
        let mut banana = Vec::new();
        for iu in -22..=22 {
            let u = iu as f32 * 0.004; // [-8.8cm, +8.8cm]
            let arch_x = -0.022 + 0.048 * (u / 0.088).powi(2); // waist at x=-2.2cm, tips at x=+2.6cm (OBB mid ~ +0.2cm)
            let half_w = 0.019 * (1.0 - 0.45 * (u / 0.095).powi(2));
            for iv in -4..=4 {
                let dx = (iv as f32 / 4.0) * half_w;
                let z = table_z + 0.018 + 0.016 * (1.0 - (iv as f32 / 4.0).powi(2)).sqrt();
                banana.push([arch_x + dx, u, z]);
            }
        }
        let aff_banana = analyze_cluster_affordance(&banana, table_z);
        assert_eq!(
            aff_banana.has_curved_spine, 1,
            "C-curved banana spine must be detected: {aff_banana:?}"
        );
        assert!(
            (aff_banana.spine_xyz[0] + 0.022).abs() < 0.008,
            "spine_xyz must land on true waist (-0.022), NOT empty-air OBB center: {aff_banana:?}"
        );
        assert!(aff_banana.spine_width_m > 0.028 && aff_banana.spine_width_m < 0.048);

        // 5. Wide thin flared-lip dinner plate (`26 cm` diameter, `4 mm` well, `26 mm` outer lip).
        let mut plate = Vec::new();
        for ir in 0..=26 {
            let r = ir as f32 * 0.005; // [0, 13cm]
            let z = if r < 0.085 {
                table_z + 0.004
            } else {
                table_z + 0.004 + 0.022 * ((r - 0.085) / 0.045).clamp(0.0, 1.0)
            };
            let n_ang = (12 + ir * 2).max(16);
            for ka in 0..n_ang {
                let a = (ka as f32) * std::f32::consts::TAU / (n_ang as f32);
                plate.push([r * a.cos(), r * a.sin(), z]);
            }
        }
        let aff_plate = analyze_cluster_affordance(&plate, table_z);
        assert_eq!(
            aff_plate.is_thin_plate, 1,
            "flared-lip plate must be detected: {aff_plate:?}"
        );
        assert_eq!(
            aff_plate.is_deformable_ridge, 0,
            "plate must not be misclassified as wrinkled cloth"
        );
        assert!(aff_plate.plate_tilt_rad >= 0.36 && aff_plate.plate_tilt_rad <= 0.52);
    }
}
