//! C-ABI exports of `fulcrum-control` for Python/C agents (loaded via `ctypes`).
//! Matrices are row-major `[f64; 9]`, points are packed `[x, y, z]` triples.

use crate::motion::{
    MotionTiming, TimedTrajectory, blend_corners, estimate_payload_mass_kg, payload_duration_scale,
};
use nalgebra::{Matrix3, Vector3};

/// Plan a smooth timed motion through `n_points` waypoints and write one sample per control step.
///
/// Returns the number of steps written, `-(steps needed)` if `max_steps` is too small, or `0`
/// on invalid input. Outputs: `out_pos`/`out_vel` hold `3 * steps`, `out_rot` holds `9 * steps`.
///
/// # Safety
/// All pointers must be valid for the documented lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_plan_motion(
    points: *const f64,
    n_points: u32,
    rot_start: *const f64,
    rot_end: *const f64,
    nominal_speed_m_s: f64,
    control_freq_hz: f64,
    payload_mass_kg: f64,
    payload_ref_mass_kg: f64,
    blend_radius_m: f64,
    out_pos: *mut f64,
    out_vel: *mut f64,
    out_rot: *mut f64,
    max_steps: u32,
) -> i32 {
    if points.is_null() || rot_start.is_null() || rot_end.is_null() || n_points == 0 {
        return 0;
    }
    let raw = unsafe { std::slice::from_raw_parts(points, 3 * n_points as usize) };
    let pts: Vec<Vector3<f64>> = raw
        .chunks_exact(3)
        .map(|c| Vector3::new(c[0], c[1], c[2]))
        .collect();
    let r0 = Matrix3::from_row_slice(unsafe { std::slice::from_raw_parts(rot_start, 9) });
    let r1 = Matrix3::from_row_slice(unsafe { std::slice::from_raw_parts(rot_end, 9) });
    let path = blend_corners(&pts, blend_radius_m, 5);
    let timing = MotionTiming {
        nominal_speed_m_s,
        control_freq_hz,
        payload_mass_kg,
        payload_ref_mass_kg,
    };
    let traj = TimedTrajectory::new(&path, r0, r1, timing);
    let steps = traj.horizon_steps;
    if steps > max_steps as usize {
        return -(steps as i32);
    }
    if out_pos.is_null() || out_vel.is_null() || out_rot.is_null() {
        return 0;
    }
    let pos = unsafe { std::slice::from_raw_parts_mut(out_pos, 3 * steps) };
    let vel = unsafe { std::slice::from_raw_parts_mut(out_vel, 3 * steps) };
    let rot = unsafe { std::slice::from_raw_parts_mut(out_rot, 9 * steps) };
    for k in 0..steps {
        let s = traj.sample(k);
        pos[3 * k..3 * k + 3].copy_from_slice(s.pos.as_slice());
        vel[3 * k..3 * k + 3].copy_from_slice(s.vel.as_slice());
        rot[9 * k..9 * k + 9].copy_from_slice(s.rot.transpose().as_slice()); // column-major -> row-major
    }
    steps as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_payload_duration_scale(payload_mass_kg: f64, ref_mass_kg: f64) -> f64 {
    payload_duration_scale(payload_mass_kg, ref_mass_kg)
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_estimate_payload_mass_kg(
    hx: f64,
    hy: f64,
    hz: f64,
    is_thin_plate: bool,
) -> f64 {
    estimate_payload_mass_kg([hx, hy, hz], is_thin_plate)
}

/// Corner-blend `n_points` waypoints into `out_points` (capacity `max_out` points).
/// Returns points written, `-(points needed)` if capacity is too small, `0` on invalid input.
///
/// # Safety
/// `points` must hold `3 * n_points` values and `out_points` `3 * max_out` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_blend_corners(
    points: *const f64,
    n_points: u32,
    radius_m: f64,
    out_points: *mut f64,
    max_out: u32,
) -> i32 {
    if points.is_null() || out_points.is_null() || n_points == 0 {
        return 0;
    }
    let raw = unsafe { std::slice::from_raw_parts(points, 3 * n_points as usize) };
    let pts: Vec<Vector3<f64>> = raw
        .chunks_exact(3)
        .map(|c| Vector3::new(c[0], c[1], c[2]))
        .collect();
    let out = blend_corners(&pts, radius_m, 5);
    if out.len() > max_out as usize {
        return -(out.len() as i32);
    }
    let dst = unsafe { std::slice::from_raw_parts_mut(out_points, 3 * out.len()) };
    for (k, p) in out.iter().enumerate() {
        dst[3 * k..3 * k + 3].copy_from_slice(p.as_slice());
    }
    out.len() as i32
}
