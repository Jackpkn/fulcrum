//! Native `SO(3)`, Quintic-Bezier Trajectory Profiling, Camera Unprojection,
//! Spheroid/Grasp Geometry, and Parking Synthesis exposed over C-ABI in `libfulcrum_memory`.

use core::f64::consts::PI;
use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

#[inline]
fn mat3_from_row_major(m: &[f64]) -> Matrix3<f64> {
    Matrix3::new(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8])
}

#[inline]
fn write_mat3_row_major(m: &Matrix3<f64>, out: &mut [f64]) {
    out[0] = m[(0, 0)];
    out[1] = m[(0, 1)];
    out[2] = m[(0, 2)];
    out[3] = m[(1, 0)];
    out[4] = m[(1, 1)];
    out[5] = m[(1, 2)];
    out[6] = m[(2, 0)];
    out[7] = m[(2, 1)];
    out[8] = m[(2, 2)];
}

#[inline]
pub fn build_ee_rot_mat(yaw_rad: f64, tilt_deg: f64, tilt_dir_rad: f64) -> Matrix3<f64> {
    let (s, c) = yaw_rad.sin_cos();
    let r_z = Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
    let r_down = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    let r_base = r_z * r_down;
    if tilt_deg.abs() < 1e-3 {
        return r_base;
    }
    let axis = Vector3::new(tilt_dir_rad.sin(), -tilt_dir_rad.cos(), 0.0);
    let ang = tilt_deg.clamp(0.0, 95.0).to_radians();
    let r_tilt = Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axis), ang);
    r_tilt.matrix() * r_base
}

#[inline]
pub fn so3_error_vec(r_des: &Matrix3<f64>, r_cur: &Matrix3<f64>) -> [f64; 3] {
    let r_err = r_des * r_cur.transpose();
    let tr = ((r_err[(0, 0)] + r_err[(1, 1)] + r_err[(2, 2)] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let angle = tr.acos();
    let vee = [
        0.5 * (r_err[(2, 1)] - r_err[(1, 2)]),
        0.5 * (r_err[(0, 2)] - r_err[(2, 0)]),
        0.5 * (r_err[(1, 0)] - r_err[(0, 1)]),
    ];
    let s = angle.sin();
    if angle < 1e-4 || s.abs() < 1e-4 {
        vee
    } else {
        let scale = angle / s;
        [vee[0] * scale, vee[1] * scale, vee[2] * scale]
    }
}

#[inline]
pub fn slerp_mat3(r0: &Matrix3<f64>, r1: &Matrix3<f64>, alpha: f64) -> Matrix3<f64> {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.0 {
        return *r0;
    }
    if a >= 1.0 {
        return *r1;
    }
    let q0 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r0));
    let q1 = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r1));
    *q0.slerp(&q1, a).to_rotation_matrix().matrix()
}

/// Construct world-frame EE rotation matrix (`3x3` row-major) for `(yaw_rad, tilt_deg, tilt_dir_rad)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_build_ee_rot(
    yaw_rad: f64,
    tilt_deg: f64,
    tilt_dir_rad: f64,
    out_mat9: *mut f64,
) {
    if out_mat9.is_null() {
        return;
    }
    let out = unsafe { core::slice::from_raw_parts_mut(out_mat9, 9) };
    let m = build_ee_rot_mat(yaw_rad, tilt_deg, tilt_dir_rad);
    write_mat3_row_major(&m, out);
}

/// Compute axis-angle rotation error vector `omega[3]` steering `r_cur -> r_des`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_so3_rot_error(
    r_des9: *const f64,
    r_cur9: *const f64,
    out_omega3: *mut f64,
) {
    if r_des9.is_null() || r_cur9.is_null() || out_omega3.is_null() {
        return;
    }
    let d = mat3_from_row_major(unsafe { core::slice::from_raw_parts(r_des9, 9) });
    let c = mat3_from_row_major(unsafe { core::slice::from_raw_parts(r_cur9, 9) });
    let out = unsafe { core::slice::from_raw_parts_mut(out_omega3, 3) };
    out.copy_from_slice(&so3_error_vec(&d, &c));
}

/// Geodesic `SO(3)` SLERP between two row-major `3x3` rotation matrices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_slerp_rot(
    r0_9: *const f64,
    r1_9: *const f64,
    alpha: f64,
    out_mat9: *mut f64,
) {
    if r0_9.is_null() || r1_9.is_null() || out_mat9.is_null() {
        return;
    }
    let m0 = mat3_from_row_major(unsafe { core::slice::from_raw_parts(r0_9, 9) });
    let m1 = mat3_from_row_major(unsafe { core::slice::from_raw_parts(r1_9, 9) });
    let out = unsafe { core::slice::from_raw_parts_mut(out_mat9, 9) };
    write_mat3_row_major(&slerp_mat3(&m0, &m1, alpha), out);
}

#[inline]
pub fn quintic_s_ds(tau: f64) -> (f64, f64) {
    let t = tau.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t3 * t;
    let t5 = t4 * t;
    (
        10.0 * t3 - 15.0 * t4 + 6.0 * t5,
        30.0 * t2 - 60.0 * t3 + 30.0 * t4,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_estimate_payload_mass_kg(
    half_extents3: *const f64,
    is_thin_plate: u32,
) -> f64 {
    if half_extents3.is_null() {
        return if is_thin_plate != 0 { 0.28 } else { 0.0 };
    }
    let he = unsafe { core::slice::from_raw_parts(half_extents3, 3) };
    if is_thin_plate != 0 {
        let r = 0.5 * (he[0] + he[1]);
        (PI * r * r * 5.2).clamp(0.08, 0.65)
    } else {
        let vol = 8.0 * he[0] * he[1] * he[2];
        (vol * 380.0).clamp(0.03, 0.75)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_payload_duration_scale(payload_mass_kg: f64, m_ref_kg: f64) -> f64 {
    (1.0 + payload_mass_kg.max(0.0) / m_ref_kg.max(1e-4)).sqrt()
}

/// Insert quadratic-Bezier corner fillets at interior waypoints; returns total output waypoints written.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_build_blended_arc(
    pts_xyz: *const f64,
    n_pts: usize,
    blend_radius_m: f64,
    samples_per_corner: i32,
    out_xyz: *mut f64,
    max_out: usize,
) -> usize {
    if pts_xyz.is_null() || out_xyz.is_null() || n_pts == 0 || max_out == 0 {
        return 0;
    }
    let inp = unsafe { core::slice::from_raw_parts(pts_xyz, n_pts * 3) };
    let pts: Vec<Vector3<f64>> = (0..n_pts)
        .map(|i| Vector3::new(inp[3 * i], inp[3 * i + 1], inp[3 * i + 2]))
        .collect();
    let mut arc: Vec<Vector3<f64>> =
        Vec::with_capacity(n_pts * (samples_per_corner.max(1) as usize + 2));
    arc.push(pts[0]);
    if pts.len() > 2 && blend_radius_m > 1e-4 {
        let n_c = samples_per_corner.max(3) as usize;
        for i in 1..(pts.len() - 1) {
            let v_in = pts[i] - pts[i - 1];
            let v_out = pts[i + 1] - pts[i];
            let d_in = v_in.norm();
            let d_out = v_out.norm();
            if d_in < 0.015 || d_out < 0.015 {
                arc.push(pts[i]);
                continue;
            }
            let rb = blend_radius_m.min(0.38 * d_in).min(0.38 * d_out);
            let a_pt = pts[i] - v_in * (rb / d_in);
            let b_pt = pts[i] + v_out * (rb / d_out);
            for k in 0..=n_c {
                let u = k as f64 / n_c as f64;
                let om = 1.0 - u;
                arc.push(a_pt * (om * om) + pts[i] * (2.0 * om * u) + b_pt * (u * u));
            }
        }
        if let Some(last) = pts.last() {
            arc.push(*last);
        }
    } else {
        arc.extend_from_slice(&pts[1..]);
    }

    let n_write = arc.len().min(max_out);
    let out = unsafe { core::slice::from_raw_parts_mut(out_xyz, n_write * 3) };
    for (i, p) in arc.iter().take(n_write).enumerate() {
        out[3 * i] = p[0];
        out[3 * i + 1] = p[1];
        out[3 * i + 2] = p[2];
    }
    n_write
}

/// Evaluate an entire payload-scaled quintic min-jerk + SO(3) SLERP trajectory across `pts_xyz`.
/// Returns step count written into `out_pos[..*3]`, `out_vel[..*3]`, `out_rot9[..*9]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_quintic_slerp_trajectory(
    pts_xyz: *const f64,
    n_pts: usize,
    r0_9: *const f64,
    r1_9: *const f64,
    nominal_speed_m_s: f64,
    control_freq_hz: f64,
    payload_mass_kg: f64,
    out_pos: *mut f64,
    out_vel: *mut f64,
    out_rot9: *mut f64,
    max_steps: usize,
) -> usize {
    if pts_xyz.is_null()
        || r0_9.is_null()
        || r1_9.is_null()
        || out_pos.is_null()
        || out_vel.is_null()
        || out_rot9.is_null()
        || n_pts == 0
        || max_steps == 0
    {
        return 0;
    }
    let inp = unsafe { core::slice::from_raw_parts(pts_xyz, n_pts * 3) };
    let mut pts: Vec<Vector3<f64>> = (0..n_pts)
        .map(|i| Vector3::new(inp[3 * i], inp[3 * i + 1], inp[3 * i + 2]))
        .collect();
    if pts.len() < 2 {
        pts.push(pts[0]);
    }
    let r0 = mat3_from_row_major(unsafe { core::slice::from_raw_parts(r0_9, 9) });
    let r1 = mat3_from_row_major(unsafe { core::slice::from_raw_parts(r1_9, 9) });

    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for i in 0..(pts.len() - 1) {
        let len = (pts[i + 1] - pts[i]).norm();
        cum.push(cum[i] + len);
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    let err_vec = so3_error_vec(&r1, &r0);
    let ang_rad =
        (err_vec[0] * err_vec[0] + err_vec[1] * err_vec[1] + err_vec[2] * err_vec[2]).sqrt();
    let scale = fulcrum_payload_duration_scale(payload_mass_kg, 0.22);
    let t_trans = total_len / nominal_speed_m_s.max(0.05);
    let t_rot = ang_rad / 1.9;
    let duration_s = (t_trans.max(t_rot) * scale).max(0.30);
    let freq = control_freq_hz.max(1.0);
    let horizon = ((duration_s * freq).ceil() as usize).max(6).min(max_steps);
    let eff_dur = (horizon as f64) / freq;

    let pos_out = unsafe { core::slice::from_raw_parts_mut(out_pos, horizon * 3) };
    let vel_out = unsafe { core::slice::from_raw_parts_mut(out_vel, horizon * 3) };
    let rot_out = unsafe { core::slice::from_raw_parts_mut(out_rot9, horizon * 9) };

    for step in 0..horizon {
        let tau = ((step + 1) as f64 / horizon as f64).clamp(0.0, 1.0);
        let (s, ds) = quintic_s_ds(tau);
        let r_ref = slerp_mat3(&r0, &r1, s);
        write_mat3_row_major(&r_ref, &mut rot_out[step * 9..step * 9 + 9]);
        if total_len < 1e-6 {
            let p_end = pts[pts.len() - 1];
            pos_out[step * 3] = p_end[0];
            pos_out[step * 3 + 1] = p_end[1];
            pos_out[step * 3 + 2] = p_end[2];
            vel_out[step * 3..step * 3 + 3].fill(0.0);
            continue;
        }
        let arc_s = s * total_len;
        let mut idx = cum.partition_point(|&v| v <= arc_s).saturating_sub(1);
        if idx > pts.len() - 2 {
            idx = pts.len() - 2;
        }
        let seg_len = (cum[idx + 1] - cum[idx]).max(1e-6);
        let local_u = ((arc_s - cum[idx]) / seg_len).clamp(0.0, 1.0);
        let seg_vec = pts[idx + 1] - pts[idx];
        let p_ref = pts[idx] + seg_vec * local_u;
        let speed = (total_len * ds) / eff_dur.max(1e-4);
        let tangent = seg_vec / seg_len;
        let v_ref = tangent * speed;
        pos_out[step * 3] = p_ref[0];
        pos_out[step * 3 + 1] = p_ref[1];
        pos_out[step * 3 + 2] = p_ref[2];
        vel_out[step * 3] = v_ref[0];
        vel_out[step * 3 + 1] = v_ref[1];
        vel_out[step * 3 + 2] = v_ref[2];
    }
    horizon
}

/// Linearize normalized MuJoCo/OpenGL depth buffer `[0, 1]` into metric Z-depth (m).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_linearize_depth_f32(
    in_buf: *const f32,
    n: usize,
    znear: f32,
    zfar: f32,
    out_buf: *mut f32,
) {
    if in_buf.is_null() || out_buf.is_null() || n == 0 {
        return;
    }
    let inp = unsafe { core::slice::from_raw_parts(in_buf, n) };
    let out = unsafe { core::slice::from_raw_parts_mut(out_buf, n) };
    let k = 1.0 - znear / zfar.max(1e-6);
    for (i, &d) in inp.iter().enumerate() {
        let denom = (1.0 - d * k).max(1e-6);
        out[i] = znear / denom;
    }
}

/// Unproject pixel `(u, v)` to world 3D `[x, y, z]` using calibrated median patch depth.
/// Returns `1` on valid depth, `0` otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_unproject_pixel_3d(
    depth_m: *const f32,
    width: i32,
    height: i32,
    u: f64,
    v: f64,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    z_sign: f64,
    cam_rot9: *const f64,
    cam_pos3: *const f64,
    patch_radius: i32,
    out_depth: *mut f64,
    out_xyz3: *mut f64,
) -> i32 {
    if depth_m.is_null()
        || cam_rot9.is_null()
        || cam_pos3.is_null()
        || out_xyz3.is_null()
        || width <= 0
        || height <= 0
    {
        return 0;
    }
    let ui = u.round() as i32;
    let vi = v.round() as i32;
    if ui < 0 || ui >= width || vi < 0 || vi >= height {
        return 0;
    }
    let d_slice =
        unsafe { core::slice::from_raw_parts(depth_m, (width as usize) * (height as usize)) };
    let r = patch_radius.max(0);
    let mut vals: Vec<f32> = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
    for yy in (vi - r).max(0)..=(vi + r).min(height - 1) {
        let row = yy as usize * width as usize;
        for xx in (ui - r).max(0)..=(ui + r).min(width - 1) {
            let z = d_slice[row + xx as usize];
            if z.is_finite() && z > 0.05 && z < 5.0 {
                vals.push(z);
            }
        }
    }
    if vals.is_empty() {
        return 0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    let depth = if vals.len() % 2 == 1 {
        vals[mid] as f64
    } else {
        0.5 * (vals[mid - 1] as f64 + vals[mid] as f64)
    };
    let x_cam = (u - cx) / fx * depth;
    let y_cam = (cy - v) / fy * depth;
    let z_cam = z_sign * depth;
    let cmat = mat3_from_row_major(unsafe { core::slice::from_raw_parts(cam_rot9, 9) });
    let cp = unsafe { core::slice::from_raw_parts(cam_pos3, 3) };
    let pw = cmat * Vector3::new(x_cam, y_cam, z_cam) + Vector3::new(cp[0], cp[1], cp[2]);
    if !out_depth.is_null() {
        unsafe { *out_depth = depth };
    }
    let out = unsafe { core::slice::from_raw_parts_mut(out_xyz3, 3) };
    out[0] = pw[0];
    out[1] = pw[1];
    out[2] = pw[2];
    1
}

/// Find closest collision-free tabletop parking coordinate (`cl_xyz_r` packed `[x, y, rad]` per cluster).
/// Returns `1` on success, `0` if none fits within workspace.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_find_clear_parking(
    bx: f64,
    by: f64,
    b_rad: f64,
    blocker_hz: f64,
    avoid_xy: *const f64,
    n_avoid: usize,
    cl_xy_r: *const f64,
    n_cl: usize,
    table_z: f64,
    ws_min3: *const f64,
    ws_max3: *const f64,
    out_xyz3: *mut f64,
) -> i32 {
    if ws_min3.is_null() || ws_max3.is_null() || out_xyz3.is_null() {
        return 0;
    }
    let ws_min = unsafe { core::slice::from_raw_parts(ws_min3, 3) };
    let ws_max = unsafe { core::slice::from_raw_parts(ws_max3, 3) };
    let avoid = if n_avoid > 0 && !avoid_xy.is_null() {
        unsafe { core::slice::from_raw_parts(avoid_xy, n_avoid * 2) }
    } else {
        &[]
    };
    let clusters = if n_cl > 0 && !cl_xy_r.is_null() {
        unsafe { core::slice::from_raw_parts(cl_xy_r, n_cl * 3) }
    } else {
        &[]
    };
    let mut best: Option<(f64, f64, f64)> = None;
    for &ring_r in &[0.14_f64, 0.20, 0.26] {
        for k in 0..12 {
            let ang = k as f64 * (2.0 * PI / 12.0);
            let cx = bx + ring_r * ang.cos();
            let cy = by + ring_r * ang.sin();
            if cx < ws_min[0] + b_rad
                || cx > ws_max[0] - b_rad
                || cy < ws_min[1] + b_rad
                || cy > ws_max[1] - b_rad
            {
                continue;
            }
            let hits_avoid = (0..n_avoid)
                .any(|i| (cx - avoid[2 * i]).hypot(cy - avoid[2 * i + 1]) < b_rad + 0.06);
            if hits_avoid {
                continue;
            }
            let hits_cl = (0..n_cl).any(|i| {
                let ox = clusters[3 * i];
                let oy = clusters[3 * i + 1];
                let o_rad = clusters[3 * i + 2];
                (ox - bx).hypot(oy - by) >= 0.03 && (cx - ox).hypot(cy - oy) < b_rad + o_rad + 0.015
            });
            if !hits_cl && best.is_none_or(|(_, _, c)| ring_r < c) {
                best = Some((cx, cy, ring_r));
            }
        }
        if best.is_some() {
            break;
        }
    }
    match best {
        Some((cx, cy, _)) => {
            let out = unsafe { core::slice::from_raw_parts_mut(out_xyz3, 3) };
            out[0] = (cx * 10000.0).round() / 10000.0;
            out[1] = (cy * 10000.0).round() / 10000.0;
            out[2] = ((table_z + blocker_hz + 0.030) * 10000.0).round() / 10000.0;
            1
        }
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_is_rolling_spheroid(half_extents3: *const f64) -> u32 {
    if half_extents3.is_null() {
        return 0;
    }
    let he = unsafe { core::slice::from_raw_parts(half_extents3, 3) };
    let mut vals = [
        he[0].abs().max(1e-4),
        he[1].abs().max(1e-4),
        he[2].abs().max(1e-4),
    ];
    vals.sort_by(|a, b| a.total_cmp(b));
    u32::from(vals[2] / vals[0] <= 1.48 && (2.0 * vals[2]) <= 0.115)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn so3_rot_error_and_slerp_roundtrip() {
        let r0 = build_ee_rot_mat(0.2, 0.0, 0.0);
        let r1 = build_ee_rot_mat(0.8, 24.0, -0.4);
        let rm = slerp_mat3(&r0, &r1, 0.5);
        let e0 = so3_error_vec(&rm, &r0);
        let e1 = so3_error_vec(&r1, &rm);
        let n0 = (e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2]).sqrt();
        let n1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
        assert!((n0 - n1).abs() < 1e-6);
    }

    #[test]
    fn quintic_arc_and_trajectory_preserve_endpoints_with_zero_velocity_stop() {
        let pts = [0.0, 0.0, 0.8, 0.15, 0.10, 1.0, 0.30, 0.0, 0.8];
        let mut arc = [0.0; 64 * 3];
        let n_arc =
            unsafe { fulcrum_build_blended_arc(pts.as_ptr(), 3, 0.04, 4, arc.as_mut_ptr(), 64) };
        assert!(n_arc >= 7);
        let r0 = build_ee_rot_mat(0.0, 0.0, 0.0);
        let r1 = build_ee_rot_mat(0.5, 22.0, 0.0);
        let mut r0_raw = [0.0; 9];
        let mut r1_raw = [0.0; 9];
        write_mat3_row_major(&r0, &mut r0_raw);
        write_mat3_row_major(&r1, &mut r1_raw);
        let mut pos = [0.0; 256 * 3];
        let mut vel = [0.0; 256 * 3];
        let mut rot = [0.0; 256 * 9];
        let steps = unsafe {
            fulcrum_quintic_slerp_trajectory(
                arc.as_ptr(),
                n_arc,
                r0_raw.as_ptr(),
                r1_raw.as_ptr(),
                0.42,
                20.0,
                0.28,
                pos.as_mut_ptr(),
                vel.as_mut_ptr(),
                rot.as_mut_ptr(),
                256,
            )
        };
        assert!(steps >= 6);
        let last = steps - 1;
        assert!((pos[last * 3] - 0.30).abs() < 1e-6);
        assert!(vel[last * 3].abs() < 1e-6 && vel[last * 3 + 1].abs() < 1e-6);
    }
}
