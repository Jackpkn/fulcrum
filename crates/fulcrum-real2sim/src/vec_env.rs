use crate::error::{Real2SimError, Result};
use crate::mjcf_builder::{MujocoXmlCompiler, SceneCompiler};
use crate::physics_band::SceneVariant;
use crate::reward::EnvStateView;
use crate::schema::SceneSpec;
use std::ffi::{CStr, CString, c_char};
use std::ptr::NonNull;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VecMeta {
    pub num_envs: i32,
    pub nq: i32,
    pub nv: i32,
    pub nu: i32,
    pub nbody: i32,
    pub njnt: i32,
    pub dt: f64,
}

pub(crate) mod ffi {
    use super::VecMeta;
    use std::ffi::c_char;

    #[repr(C)]
    pub(crate) struct R2SVecPoolOpaque {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub(crate) fn r2s_vec_create(
            xml: *const c_char,
            num_envs: i32,
            num_threads: i32,
            err_buf: *mut c_char,
            err_cap: i32,
        ) -> *mut R2SVecPoolOpaque;
        pub(crate) fn r2s_vec_destroy(pool: *mut R2SVecPoolOpaque);
        pub(crate) fn r2s_vec_meta(pool: *const R2SVecPoolOpaque, out_meta: *mut VecMeta) -> i32;
        pub(crate) fn r2s_vec_joint_qpos_adr(
            pool: *const R2SVecPoolOpaque,
            joint_name: *const c_char,
        ) -> i32;
        pub(crate) fn r2s_vec_body_id(
            pool: *const R2SVecPoolOpaque,
            body_name: *const c_char,
        ) -> i32;
        pub(crate) fn r2s_vec_geom_id(
            pool: *const R2SVecPoolOpaque,
            geom_name: *const c_char,
        ) -> i32;
        pub(crate) fn r2s_vec_reset(pool: *mut R2SVecPoolOpaque, env_idx: i32) -> i32;
        pub(crate) fn r2s_vec_set_body_mass(
            pool: *mut R2SVecPoolOpaque,
            env_idx: i32,
            body_id: i32,
            mass: f64,
        ) -> i32;
        pub(crate) fn r2s_vec_set_geom_friction(
            pool: *mut R2SVecPoolOpaque,
            env_idx: i32,
            geom_id: i32,
            slide_friction: f64,
        ) -> i32;
        pub(crate) fn r2s_vec_set_joint_damping(
            pool: *mut R2SVecPoolOpaque,
            env_idx: i32,
            joint_name: *const c_char,
            damping: f64,
        ) -> i32;
        pub(crate) fn r2s_vec_set_body_pose(
            pool: *mut R2SVecPoolOpaque,
            env_idx: i32,
            qpos_adr: i32,
            xyz: *const f64,
            quat_wxyz: *const f64,
        ) -> i32;
        pub(crate) fn r2s_vec_step(
            pool: *mut R2SVecPoolOpaque,
            actions: *const f64,
            substeps: i32,
            out_max_contact_force: *mut f64,
            out_nan_flags: *mut u8,
        ) -> i32;
        pub(crate) fn r2s_vec_read_state(
            pool: *const R2SVecPoolOpaque,
            out_qpos: *mut f64,
            out_qvel: *mut f64,
            out_body_xpos: *mut f64,
            out_body_xquat: *mut f64,
        ) -> i32;
    }
}

use ffi::*;

/// Batched simulation observation output across `num_envs` parallel worlds.
#[derive(Debug, Clone)]
pub struct StepBatch {
    pub num_envs: usize,
    pub nq: usize,
    pub nv: usize,
    pub nbody: usize,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub body_xpos: Vec<f64>,
    pub body_xquat: Vec<f64>,
    pub max_contact_force: Vec<f64>,
}

impl StepBatch {
    pub fn view(&self, env_idx: usize) -> Option<EnvStateView<'_>> {
        if env_idx >= self.num_envs {
            return None;
        }
        let q0 = env_idx * self.nq;
        let v0 = env_idx * self.nv;
        let b0 = env_idx * self.nbody * 3;
        Some(EnvStateView {
            qpos: &self.qpos[q0..q0 + self.nq],
            qvel: &self.qvel[v0..v0 + self.nv],
            body_xpos: &self.body_xpos[b0..b0 + self.nbody * 3],
            max_contact_force_n: self.max_contact_force[env_idx],
        })
    }
}

/// Thread-pooled C++/MuJoCo vectorized simulation engine with domain randomization.
pub struct VecSimEnv {
    pool: NonNull<R2SVecPoolOpaque>,
    meta: VecMeta,
    qpos_buf: Vec<f64>,
    qvel_buf: Vec<f64>,
    xpos_buf: Vec<f64>,
    xquat_buf: Vec<f64>,
    force_buf: Vec<f64>,
    nan_buf: Vec<u8>,
}

unsafe impl Send for VecSimEnv {}

impl VecSimEnv {
    /// Compile a validated `SceneSpec` into `num_envs` parallel MuJoCo instances.
    pub fn from_spec(spec: &SceneSpec, num_envs: usize, num_threads: usize) -> Result<Self> {
        let xml = MujocoXmlCompiler.compile(spec, None)?;
        Self::from_xml(&xml, num_envs, num_threads)
    }

    pub fn from_xml(xml: &str, num_envs: usize, num_threads: usize) -> Result<Self> {
        if num_envs == 0 {
            return Err(Real2SimError::Validation("num_envs must be >= 1".into()));
        }
        let c_xml = CString::new(xml)
            .map_err(|e| Real2SimError::Validation(format!("XML contains NUL byte: {e}")))?;
        let mut err_buf = vec![0u8; 1024];
        let raw = unsafe {
            r2s_vec_create(
                c_xml.as_ptr(),
                num_envs as i32,
                num_threads as i32,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len() as i32,
            )
        };
        let pool = NonNull::new(raw).ok_or_else(|| {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            Real2SimError::Compile(msg)
        })?;

        let mut meta = VecMeta::default();
        if unsafe { r2s_vec_meta(pool.as_ptr(), &mut meta) } != 0 {
            unsafe { r2s_vec_destroy(pool.as_ptr()) };
            return Err(Real2SimError::Runtime("failed to read VecMeta".into()));
        }

        let n = meta.num_envs as usize;
        Ok(Self {
            pool,
            meta,
            qpos_buf: vec![0.0; n * meta.nq as usize],
            qvel_buf: vec![0.0; n * meta.nv as usize],
            xpos_buf: vec![0.0; n * meta.nbody as usize * 3],
            xquat_buf: vec![0.0; n * meta.nbody as usize * 4],
            force_buf: vec![0.0; n],
            nan_buf: vec![0; n],
        })
    }

    pub fn meta(&self) -> VecMeta {
        self.meta
    }

    pub fn body_id(&self, name: &str) -> Option<usize> {
        let cname = CString::new(name).ok()?;
        let id = unsafe { r2s_vec_body_id(self.pool.as_ptr(), cname.as_ptr()) };
        (id >= 0).then_some(id as usize)
    }

    pub fn geom_id(&self, name: &str) -> Option<usize> {
        let cname = CString::new(name).ok()?;
        let id = unsafe { r2s_vec_geom_id(self.pool.as_ptr(), cname.as_ptr()) };
        (id >= 0).then_some(id as usize)
    }

    pub fn joint_qpos_adr(&self, joint_name: &str) -> Option<usize> {
        let cname = CString::new(joint_name).ok()?;
        let adr = unsafe { r2s_vec_joint_qpos_adr(self.pool.as_ptr(), cname.as_ptr()) };
        (adr >= 0).then_some(adr as usize)
    }

    pub fn reset_all(&mut self) -> Result<StepBatch> {
        if unsafe { r2s_vec_reset(self.pool.as_ptr(), -1) } != 0 {
            return Err(Real2SimError::Runtime("r2s_vec_reset(-1) failed".into()));
        }
        self.force_buf.fill(0.0);
        self.snapshot()
    }

    /// Apply a sampled `SceneVariant` in-place to environment `env_idx` with zero XML recompile.
    pub fn apply_variant(
        &mut self,
        env_idx: usize,
        support_name: &str,
        variant: &SceneVariant,
    ) -> Result<()> {
        if env_idx >= self.meta.num_envs as usize {
            return Err(Real2SimError::DimensionMismatch(format!(
                "env_idx {env_idx} >= num_envs {}",
                self.meta.num_envs
            )));
        }
        let sup_geom = format!("{support_name}_geom");
        let gid = self
            .geom_id(&sup_geom)
            .ok_or_else(|| Real2SimError::Runtime(format!("missing support geom `{sup_geom}`")))?;
        if unsafe {
            r2s_vec_set_geom_friction(
                self.pool.as_ptr(),
                env_idx as i32,
                gid as i32,
                variant.support_friction,
            )
        } != 0
        {
            return Err(Real2SimError::Runtime(
                "failed setting support friction".into(),
            ));
        }

        for ov in &variant.objects {
            let bid = self.body_id(&ov.object_id).ok_or_else(|| {
                Real2SimError::Runtime(format!("missing body `{}`", ov.object_id))
            })?;
            if unsafe {
                r2s_vec_set_body_mass(self.pool.as_ptr(), env_idx as i32, bid as i32, ov.mass_kg)
            } != 0
            {
                return Err(Real2SimError::Runtime(format!(
                    "failed setting mass on `{}`",
                    ov.object_id
                )));
            }
            let obj_geom = format!("{}_geom", ov.object_id);
            let ogid = self.geom_id(&obj_geom).ok_or_else(|| {
                Real2SimError::Runtime(format!("missing object geom `{obj_geom}`"))
            })?;
            if unsafe {
                r2s_vec_set_geom_friction(
                    self.pool.as_ptr(),
                    env_idx as i32,
                    ogid as i32,
                    ov.friction,
                )
            } != 0
            {
                return Err(Real2SimError::Runtime(format!(
                    "failed setting friction on `{obj_geom}`"
                )));
            }
            let free_j = format!("{}_free", ov.object_id);
            if let Some(adr) = self.joint_qpos_adr(&free_j) {
                if unsafe {
                    r2s_vec_set_body_pose(
                        self.pool.as_ptr(),
                        env_idx as i32,
                        adr as i32,
                        ov.pos_xyz.as_ptr(),
                        ov.quat_wxyz.as_ptr(),
                    )
                } != 0
                {
                    return Err(Real2SimError::Runtime(format!(
                        "failed setting pose on `{}`",
                        ov.object_id
                    )));
                }
            }
            if let Some((jname, damping)) = &ov.joint_damping {
                let c_j = CString::new(jname.as_str())
                    .map_err(|e| Real2SimError::Validation(format!("invalid joint name: {e}")))?;
                if unsafe {
                    r2s_vec_set_joint_damping(
                        self.pool.as_ptr(),
                        env_idx as i32,
                        c_j.as_ptr(),
                        *damping,
                    )
                } != 0
                {
                    return Err(Real2SimError::Runtime(format!(
                        "failed setting damping on `{jname}`"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn step(&mut self, actions: &[f64], substeps: usize) -> Result<StepBatch> {
        let expected = self.meta.num_envs as usize * self.meta.nu as usize;
        if actions.len() != expected {
            return Err(Real2SimError::DimensionMismatch(format!(
                "expected {expected} action scalars ({} envs x {} actuators), got {}",
                self.meta.num_envs,
                self.meta.nu,
                actions.len()
            )));
        }
        if substeps == 0 {
            return Err(Real2SimError::Validation("substeps must be >= 1".into()));
        }
        let act_ptr = if expected == 0 {
            std::ptr::null()
        } else {
            actions.as_ptr()
        };
        let rc = unsafe {
            r2s_vec_step(
                self.pool.as_ptr(),
                act_ptr,
                substeps as i32,
                self.force_buf.as_mut_ptr(),
                self.nan_buf.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(Real2SimError::Runtime("r2s_vec_step failed".into()));
        }
        if let Some((bad_env, _)) = self.nan_buf.iter().enumerate().find(|&(_, &f)| f != 0) {
            return Err(Real2SimError::NonFiniteState(format!(
                "env {bad_env} produced non-finite qpos/qvel"
            )));
        }
        self.snapshot()
    }

    fn snapshot(&mut self) -> Result<StepBatch> {
        let rc = unsafe {
            r2s_vec_read_state(
                self.pool.as_ptr(),
                if self.qpos_buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    self.qpos_buf.as_mut_ptr()
                },
                if self.qvel_buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    self.qvel_buf.as_mut_ptr()
                },
                if self.xpos_buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    self.xpos_buf.as_mut_ptr()
                },
                if self.xquat_buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    self.xquat_buf.as_mut_ptr()
                },
            )
        };
        if rc != 0 {
            return Err(Real2SimError::Runtime("r2s_vec_read_state failed".into()));
        }
        Ok(StepBatch {
            num_envs: self.meta.num_envs as usize,
            nq: self.meta.nq as usize,
            nv: self.meta.nv as usize,
            nbody: self.meta.nbody as usize,
            qpos: self.qpos_buf.clone(),
            qvel: self.qvel_buf.clone(),
            body_xpos: self.xpos_buf.clone(),
            body_xquat: self.xquat_buf.clone(),
            max_contact_force: self.force_buf.clone(),
        })
    }
}

impl Drop for VecSimEnv {
    fn drop(&mut self) {
        unsafe { r2s_vec_destroy(self.pool.as_ptr()) };
    }
}
