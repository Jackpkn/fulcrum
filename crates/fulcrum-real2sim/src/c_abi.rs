use crate::mjcf_builder::{MujocoXmlCompiler, SceneCompiler};
use crate::physics_band::PhysicsSweepSampler;
use crate::schema::SceneSpec;
use crate::vec_env::VecMeta;
use crate::vec_env::ffi::{
    R2SVecPoolOpaque, r2s_vec_body_id, r2s_vec_create, r2s_vec_destroy, r2s_vec_geom_id,
    r2s_vec_joint_qpos_adr, r2s_vec_meta, r2s_vec_read_state, r2s_vec_reset,
    r2s_vec_set_body_friction, r2s_vec_set_body_mass, r2s_vec_set_body_pose,
    r2s_vec_set_geom_friction, r2s_vec_set_joint_damping, r2s_vec_step,
};
use std::ffi::{CStr, CString, c_char};

fn alloc_c_string(s: &str) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Compile a JSON `SceneSpec` directly into a validated MuJoCo MJCF XML string.
/// Caller must free the returned pointer with `r2s_free_cstr`.
///
/// # Safety
/// `scene_json` must be a valid NUL-terminated UTF-8 C string; `err_buf` may be null or writable up to `err_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_compile_scene_json(
    scene_json: *const c_char,
    seed: i64,
    err_buf: *mut c_char,
    err_cap: i32,
) -> *mut c_char {
    if scene_json.is_null() {
        write_c_err(err_buf, err_cap, "scene_json pointer is null");
        return std::ptr::null_mut();
    }
    let raw = unsafe { CStr::from_ptr(scene_json) }.to_string_lossy();
    let spec: SceneSpec = match serde_json::from_str(&raw) {
        Ok(s) => s,
        Err(e) => {
            write_c_err(err_buf, err_cap, &format!("invalid SceneSpec JSON: {e}"));
            return std::ptr::null_mut();
        }
    };
    let variant = if seed >= 0 {
        match PhysicsSweepSampler::sample(&spec, seed as u64) {
            Ok(v) => Some(v),
            Err(e) => {
                write_c_err(err_buf, err_cap, &e.to_string());
                return std::ptr::null_mut();
            }
        }
    } else {
        None
    };

    match MujocoXmlCompiler.compile(&spec, variant.as_ref()) {
        Ok(xml) => alloc_c_string(&xml),
        Err(e) => {
            write_c_err(err_buf, err_cap, &e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Free a C string allocated by `r2s_compile_scene_json` or `r2s_sample_variant_json`.
///
/// # Safety
/// Pointer must have been returned by this library and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_free_cstr(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}

/// Sample a deterministic `SceneVariant` JSON from a `SceneSpec` JSON and seed.
///
/// # Safety
/// `scene_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_sample_variant_json(
    scene_json: *const c_char,
    seed: u64,
    err_buf: *mut c_char,
    err_cap: i32,
) -> *mut c_char {
    if scene_json.is_null() {
        write_c_err(err_buf, err_cap, "scene_json pointer is null");
        return std::ptr::null_mut();
    }
    let raw = unsafe { CStr::from_ptr(scene_json) }.to_string_lossy();
    let spec: SceneSpec = match serde_json::from_str(&raw) {
        Ok(s) => s,
        Err(e) => {
            write_c_err(err_buf, err_cap, &format!("invalid SceneSpec JSON: {e}"));
            return std::ptr::null_mut();
        }
    };
    match PhysicsSweepSampler::sample(&spec, seed).and_then(|v| {
        serde_json::to_string(&v).map_err(|e| crate::error::Real2SimError::Runtime(e.to_string()))
    }) {
        Ok(js) => alloc_c_string(&js),
        Err(e) => {
            write_c_err(err_buf, err_cap, &e.to_string());
            std::ptr::null_mut()
        }
    }
}

fn write_c_err(buf: *mut c_char, cap: i32, msg: &str) {
    if buf.is_null() || cap <= 1 {
        return;
    }
    let max_bytes = (cap as usize) - 1;
    let bytes = msg.as_bytes();
    let n = bytes.len().min(max_bytes);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_create(
    xml: *const c_char,
    num_envs: i32,
    num_threads: i32,
    err_buf: *mut c_char,
    err_cap: i32,
) -> *mut std::ffi::c_void {
    unsafe { r2s_vec_create(xml, num_envs, num_threads, err_buf, err_cap) as *mut std::ffi::c_void }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_destroy(pool: *mut std::ffi::c_void) {
    unsafe { r2s_vec_destroy(pool as *mut R2SVecPoolOpaque) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_meta(
    pool: *const std::ffi::c_void,
    out_meta: *mut VecMeta,
) -> i32 {
    unsafe { r2s_vec_meta(pool as *const R2SVecPoolOpaque, out_meta) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_reset(pool: *mut std::ffi::c_void, env_idx: i32) -> i32 {
    unsafe { r2s_vec_reset(pool as *mut R2SVecPoolOpaque, env_idx) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_body_id(
    pool: *const std::ffi::c_void,
    body_name: *const c_char,
) -> i32 {
    unsafe { r2s_vec_body_id(pool as *const R2SVecPoolOpaque, body_name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_geom_id(
    pool: *const std::ffi::c_void,
    geom_name: *const c_char,
) -> i32 {
    unsafe { r2s_vec_geom_id(pool as *const R2SVecPoolOpaque, geom_name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_joint_qpos_adr(
    pool: *const std::ffi::c_void,
    joint_name: *const c_char,
) -> i32 {
    unsafe { r2s_vec_joint_qpos_adr(pool as *const R2SVecPoolOpaque, joint_name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_set_body_mass(
    pool: *mut std::ffi::c_void,
    env_idx: i32,
    body_id: i32,
    mass: f64,
) -> i32 {
    unsafe { r2s_vec_set_body_mass(pool as *mut R2SVecPoolOpaque, env_idx, body_id, mass) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_set_geom_friction(
    pool: *mut std::ffi::c_void,
    env_idx: i32,
    geom_id: i32,
    slide_friction: f64,
) -> i32 {
    unsafe {
        r2s_vec_set_geom_friction(
            pool as *mut R2SVecPoolOpaque,
            env_idx,
            geom_id,
            slide_friction,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_set_body_friction(
    pool: *mut std::ffi::c_void,
    env_idx: i32,
    body_id: i32,
    slide_friction: f64,
) -> i32 {
    unsafe {
        r2s_vec_set_body_friction(
            pool as *mut R2SVecPoolOpaque,
            env_idx,
            body_id,
            slide_friction,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_set_joint_damping(
    pool: *mut std::ffi::c_void,
    env_idx: i32,
    joint_name: *const c_char,
    damping: f64,
) -> i32 {
    unsafe {
        r2s_vec_set_joint_damping(pool as *mut R2SVecPoolOpaque, env_idx, joint_name, damping)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_set_body_pose(
    pool: *mut std::ffi::c_void,
    env_idx: i32,
    qpos_adr: i32,
    xyz: *const f64,
    quat_wxyz: *const f64,
) -> i32 {
    unsafe {
        r2s_vec_set_body_pose(
            pool as *mut R2SVecPoolOpaque,
            env_idx,
            qpos_adr,
            xyz,
            quat_wxyz,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_step(
    pool: *mut std::ffi::c_void,
    actions: *const f64,
    substeps: i32,
    out_max_contact_force: *mut f64,
    out_nan_flags: *mut u8,
) -> i32 {
    unsafe {
        r2s_vec_step(
            pool as *mut R2SVecPoolOpaque,
            actions,
            substeps,
            out_max_contact_force,
            out_nan_flags,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn r2s_pool_read_state(
    pool: *const std::ffi::c_void,
    out_qpos: *mut f64,
    out_qvel: *mut f64,
    out_body_xpos: *mut f64,
    out_body_xquat: *mut f64,
) -> i32 {
    unsafe {
        r2s_vec_read_state(
            pool as *const R2SVecPoolOpaque,
            out_qpos,
            out_qvel,
            out_body_xpos,
            out_body_xquat,
        )
    }
}
