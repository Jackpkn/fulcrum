//! C-ABI "arm mirror": a Rust kinematic copy of any MuJoCo robot (e.g. robosuite/LIBERO's Panda) so
//! Python platform adapters get IK and collision capsules from Rust instead of re-implementing them.
//! Matrices are row-major `[f64; 9]`; capsules are packed `[ax, ay, az, bx, by, bz, radius]`.

use crate::backend::MujocoBackend;
use fulcrum_control::{RobotBackend, plan_reposture, solve_pose_ik};
use fulcrum_simd::CapsuleSetSoA;
use nalgebra::{Matrix3, Vector3};
use std::ffi::CStr;
use std::os::raw::c_char;

/// Capsule role, decided once from the kinematic chain.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CapsuleKind {
    /// Proximal arm link (base side); barely moves with wrist motions.
    Proximal = 0,
    /// One of the distal arm links that sweep with the wrist.
    Distal = 1,
    /// The hand / palm body that carries the fingers.
    Hand = 2,
    Finger = 3,
}

/// Number of geometry-bearing chain bodies (ending at the hand) treated as sweeping with the wrist:
/// forearm, wrist links and hand.
const DISTAL_BODIES: usize = 5;

pub struct ArmMirror {
    backend: MujocoBackend,
    kinds: Vec<CapsuleKind>,
    names: Vec<String>,
    caps: CapsuleSetSoA,
}

impl ArmMirror {
    fn new(backend: MujocoBackend) -> Self {
        let links = &backend.spec().link_capsules;
        let mut groups: Vec<u16> = links
            .iter()
            .filter(|c| c.is_finger == 0)
            .map(|c| c.body_group)
            .collect();
        groups.sort_unstable();
        groups.dedup();
        let hand = groups.last().copied().unwrap_or(0);
        let distal_from = groups
            .get(groups.len().saturating_sub(DISTAL_BODIES))
            .copied()
            .unwrap_or(0);
        let kinds = links
            .iter()
            .map(|c| match (c.is_finger != 0, c.body_group) {
                (true, _) => CapsuleKind::Finger,
                (false, g) if g == hand => CapsuleKind::Hand,
                (false, g) if g >= distal_from => CapsuleKind::Distal,
                _ => CapsuleKind::Proximal,
            })
            .collect();
        let names = links
            .iter()
            .map(|c| {
                String::from_utf8_lossy(&c.name)
                    .trim_end_matches('\0')
                    .to_string()
            })
            .collect();
        Self {
            backend,
            kinds,
            names,
            caps: CapsuleSetSoA::default(),
        }
    }
}

fn mat_from_row_major(p: *const f64) -> Matrix3<f64> {
    Matrix3::from_row_slice(unsafe { std::slice::from_raw_parts(p, 9) })
}

fn write_err(buf: *mut c_char, len: u32, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let n = msg.len().min(len as usize - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(msg.as_ptr().cast::<c_char>(), buf, n);
        *buf.add(n) = 0;
    }
}

/// Build an arm mirror from a full MuJoCo XML string. Returns null (and fills `err`) on failure.
///
/// # Safety
/// `xml` and `ee_site` must be NUL-terminated; `err` must hold `err_len` bytes (or be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_create(
    xml: *const c_char,
    ee_site: *const c_char,
    err: *mut c_char,
    err_len: u32,
) -> *mut ArmMirror {
    if xml.is_null() || ee_site.is_null() {
        write_err(err, err_len, "null xml or ee_site");
        return std::ptr::null_mut();
    }
    let (Ok(xml), Ok(site)) = (
        unsafe { CStr::from_ptr(xml) }.to_str(),
        unsafe { CStr::from_ptr(ee_site) }.to_str(),
    ) else {
        write_err(err, err_len, "xml/ee_site not valid UTF-8");
        return std::ptr::null_mut();
    };
    match MujocoBackend::from_xml("arm_mirror", xml, site) {
        Ok(b) => Box::into_raw(Box::new(ArmMirror::new(b))),
        Err(e) => {
            write_err(err, err_len, &e);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `h` must come from `fulcrum_arm_create` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_destroy(h: *mut ArmMirror) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// Write the joint layout. Returns `dof`; fills `arm_qpos_adr[dof]`, `finger_qpos_adr[2]`,
/// `n_fingers`, `n_capsules` and `kinds[n_capsules]` (when `kinds` has room for `max_caps`).
///
/// # Safety
/// Output pointers must hold the documented lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_layout(
    h: *const ArmMirror,
    arm_qpos_adr: *mut i32,
    finger_qpos_adr: *mut i32,
    n_fingers: *mut u32,
    n_capsules: *mut u32,
    kinds: *mut u8,
    max_caps: u32,
) -> i32 {
    let Some(m) = (unsafe { h.as_ref() }) else {
        return -1;
    };
    let (arm, fingers) = m.backend.qpos_layout();
    unsafe {
        for (i, &a) in arm.iter().enumerate() {
            *arm_qpos_adr.add(i) = a as i32;
        }
        for (i, &a) in fingers.iter().enumerate() {
            *finger_qpos_adr.add(i) = a as i32;
        }
        *n_fingers = fingers.len() as u32;
        *n_capsules = m.kinds.len() as u32;
        if !kinds.is_null() && m.kinds.len() <= max_caps as usize {
            for (i, &k) in m.kinds.iter().enumerate() {
                *kinds.add(i) = k as u8;
            }
        }
    }
    arm.len() as i32
}

/// Copy capsule `idx`'s geom name into `buf`. Returns the name length or -1.
///
/// # Safety
/// `buf` must hold `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_capsule_name(
    h: *const ArmMirror,
    idx: u32,
    buf: *mut c_char,
    len: u32,
) -> i32 {
    let Some(name) = (unsafe { h.as_ref() }).and_then(|m| m.names.get(idx as usize)) else {
        return -1;
    };
    write_err(buf, len, name);
    name.len() as i32
}

/// World capsules and end-effector pose at arm joints `q[dof]` with finger slides `finger_q[n_fingers]`.
/// Returns the capsule count written to `out_caps` (7 floats each), or -1.
///
/// # Safety
/// `q` holds `dof`, `finger_q` holds `n_fingers` (or is null), `out_caps` holds `7 * max_caps`,
/// `ee_pos` 3 and `ee_rot` 9 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_capsules(
    h: *mut ArmMirror,
    q: *const f64,
    finger_q: *const f64,
    out_caps: *mut f32,
    max_caps: u32,
    ee_pos: *mut f64,
    ee_rot: *mut f64,
) -> i32 {
    let Some(m) = (unsafe { h.as_mut() }) else {
        return -1;
    };
    if q.is_null() || out_caps.is_null() {
        return -1;
    }
    let dof = m.backend.spec().dof;
    if !finger_q.is_null() {
        let n_f = m.backend.qpos_layout().1.len();
        m.backend
            .set_finger_qpos(unsafe { std::slice::from_raw_parts(finger_q, n_f) });
    }
    let q = unsafe { std::slice::from_raw_parts(q, dof) };
    let (p, r) = m.backend.forward_kinematics_capsules(q, &mut m.caps);
    let n = m.caps.len();
    if n > max_caps as usize {
        return -1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_caps, 7 * n) };
    for i in 0..n {
        let c = &m.caps;
        out[7 * i..7 * i + 7].copy_from_slice(&[
            c.ax[i], c.ay[i], c.az[i], c.bx[i], c.by[i], c.bz[i], c.rad[i],
        ]);
    }
    unsafe {
        if !ee_pos.is_null() {
            std::slice::from_raw_parts_mut(ee_pos, 3).copy_from_slice(p.as_slice());
        }
        if !ee_rot.is_null() {
            std::slice::from_raw_parts_mut(ee_rot, 9).copy_from_slice(r.transpose().as_slice());
        }
    }
    n as i32
}

/// Damped-least-squares IK from `q_seed[dof]` to the end-effector pose; writes `out_q[dof]`.
/// Returns the remaining position error (m), or a negative value on invalid input.
///
/// # Safety
/// `q_seed`/`out_q` hold `dof`, `pos` 3 and `rot` 9 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_ik(
    h: *const ArmMirror,
    q_seed: *const f64,
    pos: *const f64,
    rot: *const f64,
    max_iters: u32,
    out_q: *mut f64,
) -> f64 {
    let Some(m) = (unsafe { h.as_ref() }) else {
        return -1.0;
    };
    if q_seed.is_null() || pos.is_null() || rot.is_null() || out_q.is_null() {
        return -1.0;
    }
    let dof = m.backend.spec().dof;
    let seed = unsafe { std::slice::from_raw_parts(q_seed, dof) };
    let p = unsafe { std::slice::from_raw_parts(pos, 3) };
    let target = Vector3::new(p[0], p[1], p[2]);
    let (q, pos_err, _) = solve_pose_ik(
        &m.backend,
        seed,
        &target,
        &mat_from_row_major(rot),
        max_iters as usize,
    );
    unsafe { std::slice::from_raw_parts_mut(out_q, dof) }.copy_from_slice(&q);
    pos_err
}

/// Sync the full live `qpos` (length `nq`) into the mirror so the arm sits on its actual platform pose
/// (mobile base, torso). Returns 0, or -1 on a null handle / length mismatch.
///
/// # Safety
/// `qpos` holds `nq` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_arm_sync_qpos(
    h: *mut ArmMirror,
    qpos: *const f64,
    nq: u32,
) -> i32 {
    let Some(m) = (unsafe { h.as_mut() }) else {
        return -1;
    };
    if qpos.is_null() {
        return -1;
    }
    let q = unsafe { std::slice::from_raw_parts(qpos, nq as usize) };
    if m.backend.sync_qpos(q) { 0 } else { -1 }
}

/// Joint-space recovery path into the IK solution for `(pos, rot)` seeded from `q_nominal` (see
/// `fulcrum_control::plan_reposture`). Writes up to `max_n` samples: `out_q[n * dof]`, `out_pos[n * 3]`,
/// `out_rot[n * 9]` (row-major). Returns samples written, `-(samples needed)` if `max_n` is too small,
/// or `0` if the target has no IK solution / input is invalid.
///
/// # Safety
/// `q_now`/`q_nominal` hold `dof` values, `pos` 3, `rot` 9; outputs hold the documented lengths.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fulcrum_arm_reposture(
    h: *const ArmMirror,
    q_now: *const f64,
    q_nominal: *const f64,
    pos: *const f64,
    rot: *const f64,
    max_dq_per_step: f64,
    out_q: *mut f64,
    out_pos: *mut f64,
    out_rot: *mut f64,
    max_n: u32,
) -> i32 {
    let Some(m) = (unsafe { h.as_ref() }) else {
        return 0;
    };
    if [q_now, q_nominal, pos, rot].iter().any(|p| p.is_null())
        || out_q.is_null()
        || out_pos.is_null()
        || out_rot.is_null()
    {
        return 0;
    }
    let dof = m.backend.spec().dof;
    let (now, nominal) = unsafe {
        (
            std::slice::from_raw_parts(q_now, dof),
            std::slice::from_raw_parts(q_nominal, dof),
        )
    };
    let p = unsafe { std::slice::from_raw_parts(pos, 3) };
    let Some(path) = plan_reposture(
        &m.backend,
        now,
        nominal,
        &Vector3::new(p[0], p[1], p[2]),
        &mat_from_row_major(rot),
        max_dq_per_step,
    ) else {
        return 0;
    };
    if path.len() > max_n as usize {
        return -(path.len() as i32);
    }
    let (oq, op, or) = unsafe {
        (
            std::slice::from_raw_parts_mut(out_q, path.len() * dof),
            std::slice::from_raw_parts_mut(out_pos, path.len() * 3),
            std::slice::from_raw_parts_mut(out_rot, path.len() * 9),
        )
    };
    for (k, smp) in path.iter().enumerate() {
        oq[k * dof..(k + 1) * dof].copy_from_slice(&smp.q);
        op[k * 3..k * 3 + 3].copy_from_slice(smp.ee_pos.as_slice());
        or[k * 9..k * 9 + 9].copy_from_slice(smp.ee_rot.transpose().as_slice()); // column-major -> row-major
    }
    path.len() as i32
}
