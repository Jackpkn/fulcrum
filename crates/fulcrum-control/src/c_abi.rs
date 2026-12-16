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

// ---------------------------------------------------------------------------------------------
// Skill programs (`skills::program`): JSON in / JSON out, one primitive per call.
// ---------------------------------------------------------------------------------------------

use crate::skills::contact_program::{ContactInput, PressOrTwist, Pull, Push};
use crate::skills::pick_program::{PickInput, QueuedPick};
use crate::skills::place_program::{Carry, CarryInput, Place, PlaceInput};
use crate::skills::program::{Outcome, SkillProgram, Step};
use crate::skills::unscrew::Unscrew;
use std::ffi::CStr;
use std::os::raw::c_char;

/// Opaque running skill.
pub struct SkillHandle {
    program: Box<dyn SkillProgram>,
    last: Vec<u8>,
}

fn copy_out(bytes: &[u8], out: *mut c_char, cap: u32) -> i32 {
    if out.is_null() || bytes.len() + 1 > cap as usize {
        return -(bytes.len() as i32 + 1);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out, bytes.len());
        *out.add(bytes.len()) = 0;
    }
    bytes.len() as i32
}

fn step_json(step: &Step) -> Vec<u8> {
    serde_json::to_vec(step).unwrap_or_else(|e| {
        format!(
            r#"{{"step":"fail","fault":{{"kind":"ProtocolError","detail":"{e}"}},"report":null}}"#
        )
        .into_bytes()
    })
}

/// Start skill `name` (`"pick"`) from its JSON input. Returns null and writes the error to `err`.
///
/// # Safety
/// `name`/`input_json` must be NUL-terminated; `err` must hold `err_cap` bytes (or be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_skill_start(
    name: *const c_char,
    input_json: *const c_char,
    err: *mut c_char,
    err_cap: u32,
) -> *mut SkillHandle {
    let fail = |msg: String| {
        copy_out(msg.as_bytes(), err, err_cap);
        std::ptr::null_mut()
    };
    if name.is_null() || input_json.is_null() {
        return fail("null name or input".into());
    }
    let (Ok(name), Ok(input)) = (
        unsafe { CStr::from_ptr(name) }.to_str(),
        unsafe { CStr::from_ptr(input_json) }.to_str(),
    ) else {
        return fail("name/input not UTF-8".into());
    };
    let program: Box<dyn SkillProgram> = match name {
        "pick" => match serde_json::from_str::<PickInput>(input) {
            Ok(i) => Box::new(QueuedPick::new(i)),
            Err(e) => return fail(format!("invalid pick input: {e}")),
        },
        "push" | "press" | "twist" | "pull_articulated" | "unscrew" => {
            match serde_json::from_str::<ContactInput>(input) {
                Ok(i) => match name {
                    "push" => Box::new(Push::new(i)),
                    "press" => Box::new(PressOrTwist::press(i)),
                    "twist" => Box::new(PressOrTwist::twist(i)),
                    "unscrew" => Box::new(Unscrew::new(i)),
                    _ => Box::new(Pull::new(i)),
                },
                Err(e) => return fail(format!("invalid {name} input: {e}")),
            }
        }
        "place" => match serde_json::from_str::<PlaceInput>(input) {
            Ok(i) => Box::new(Place::new(i)),
            Err(e) => return fail(format!("invalid place input: {e}")),
        },
        "carry" | "insert" => match serde_json::from_str::<CarryInput>(input) {
            Ok(i) => Box::new(Carry::new(i)),
            Err(e) => return fail(format!("invalid {name} input: {e}")),
        },
        other => return fail(format!("unknown skill program {other:?}")),
    };
    Box::into_raw(Box::new(SkillHandle {
        program,
        last: Vec::new(),
    }))
}

/// Feed the last primitive's outcome (null on the first call) and write the next step as JSON.
/// Returns the length written, or `-(bytes needed)` if `cap` is too small (call again with the
/// same outcome is NOT needed: the pending step is kept and re-sent when `outcome_json` is null).
///
/// # Safety
/// `h` from `fulcrum_skill_start`; `outcome_json` NUL-terminated or null; `out` holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_skill_next(
    h: *mut SkillHandle,
    outcome_json: *const c_char,
    out: *mut c_char,
    cap: u32,
) -> i32 {
    let Some(sk) = (unsafe { h.as_mut() }) else {
        return 0;
    };
    let first_or_resend = outcome_json.is_null();
    if first_or_resend && !sk.last.is_empty() {
        return copy_out(&sk.last, out, cap);
    }
    let outcome = if first_or_resend {
        None
    } else {
        match unsafe { CStr::from_ptr(outcome_json) }
            .to_str()
            .map(serde_json::from_str::<Outcome>)
        {
            Ok(Ok(o)) => Some(o),
            Ok(Err(e)) => {
                sk.last = step_json(&Step::fail(
                    "ProtocolError",
                    serde_json::json!({ "detail": e.to_string() }),
                ));
                return copy_out(&sk.last, out, cap);
            }
            Err(_) => return 0,
        }
    };
    sk.last = step_json(&sk.program.next(outcome.as_ref()));
    copy_out(&sk.last, out, cap)
}

/// # Safety
/// `h` from `fulcrum_skill_start`, not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_skill_free(h: *mut SkillHandle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// # Safety
/// input is a NUL-terminated JSON string. out is writable for cap bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_motion_proposals(
    input: *const c_char,
    out: *mut c_char,
    cap: u32,
) -> i32 {
    if input.is_null() {
        return -1;
    }
    let data = unsafe { CStr::from_ptr(input) }.to_bytes();
    if data.len() > 262144 {
        return -1;
    }
    let result = crate::proposals::evaluate(data);
    copy_out(result.to_string().as_bytes(), out, cap)
}

use crate::scene_cache::{Bounds, Scene};
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_scene_new() -> *mut Scene {
    Box::into_raw(Box::new(Scene::default()))
}
/// # Safety
/// Exclusive handle returned by fulcrum_scene_new. Free exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_scene_free(h: *mut Scene) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}
/// # Safety
/// Handle must be live and exclusive. Input is a NUL-terminated observation JSON.
/// Output points at cap writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_scene_update(
    h: *mut Scene,
    input: *const c_char,
    width: f64,
    out: *mut c_char,
    cap: u32,
) -> i32 {
    if h.is_null() || input.is_null() || out.is_null() {
        return -1;
    }
    let raw = unsafe { CStr::from_ptr(input) }.to_bytes();
    if raw.len() > 262144 {
        return -1;
    }
    #[derive(serde::Deserialize)]
    struct Observation {
        boxes: Vec<Bounds>,
        reference: Option<[[f64; 3]; 4]>,
    }
    let Ok(Observation { boxes, reference }) = serde_json::from_slice::<Observation>(raw) else {
        return -1;
    };
    let Some(frame) = unsafe { &mut *h }.observe(&boxes, width, reference) else {
        return -1;
    };
    copy_out(&serde_json::to_vec(&frame).unwrap_or_default(), out, cap)
}
