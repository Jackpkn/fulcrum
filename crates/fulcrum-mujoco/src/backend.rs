//! Direct Rust `RobotBackend` implementation over MuJoCo C-API (`mj_bridge.c`).

use crate::scene::{SceneObjectSpec, build_workcell_xml};
use fulcrum_control::{ArmState, KinematicsFrame, RobotBackend};
use fulcrum_memory::{ObservedCluster, WorldMemory, rotate_vec_by_quat};
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use fulcrum_types::{LinkCapsule, RobotSpec};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;

const MAX_ARM_DOF: usize = 7;
const MAX_ARM_LINKS: usize = 9;

#[repr(C)]
struct FulcrumMj {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FulcrumMjState {
    timestamp_s: f64,
    q: [f64; MAX_ARM_DOF],
    qdot: [f64; MAX_ARM_DOF],
    jaw_width_m: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FulcrumMjFk {
    ee_pos: [f64; 3],
    ee_mat: [f64; 9],
    jp: [f64; 3 * MAX_ARM_DOF],
    jr: [f64; 3 * MAX_ARM_DOF],
    link_pos: [f64; MAX_ARM_LINKS * 3],
    link_radius: [f32; MAX_ARM_LINKS],
    link_jacp: [f64; MAX_ARM_LINKS * 3 * MAX_ARM_DOF],
}

impl Default for FulcrumMjFk {
    fn default() -> Self {
        Self {
            ee_pos: [0.0; 3],
            ee_mat: [0.0; 9],
            jp: [0.0; 21],
            jr: [0.0; 21],
            link_pos: [0.0; 27],
            link_radius: [0.0; MAX_ARM_LINKS],
            link_jacp: [0.0; MAX_ARM_LINKS * 21],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FulcrumMjLimits {
    q_min: [f64; MAX_ARM_DOF],
    q_max: [f64; MAX_ARM_DOF],
    torque_limit: [f64; MAX_ARM_DOF],
    dt: f64,
    link_radius: [f32; MAX_ARM_LINKS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SceneBodyPose {
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub quat: [f32; 4],
    pub name: [c_char; 32],
}

impl Default for SceneBodyPose {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            half_extents: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            name: [0; 32],
        }
    }
}

impl SceneBodyPose {
    pub fn name_str(&self) -> &str {
        unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_str()
            .unwrap_or("")
    }
}

unsafe extern "C" {
    fn fulcrum_mj_create_from_xml(xml: *const c_char, err_buf: *mut c_char, err_len: i32)
    -> *mut FulcrumMj;
    fn fulcrum_mj_destroy(ctx: *mut FulcrumMj);
    fn fulcrum_mj_reset(ctx: *mut FulcrumMj, q_init: *const f64, settle_steps: i32);
    fn fulcrum_mj_get_limits(ctx: *const FulcrumMj, out: *mut FulcrumMjLimits);
    fn fulcrum_mj_get_state(ctx: *const FulcrumMj, out: *mut FulcrumMjState);
    fn fulcrum_mj_fk(ctx: *mut FulcrumMj, q: *const f64, out: *mut FulcrumMjFk);
    fn fulcrum_mj_dynamics(
        ctx: *mut FulcrumMj,
        q: *const f64,
        qdot: *const f64,
        out_m: *mut f64,
        out_h: *mut f64,
    );
    fn fulcrum_mj_step_torque(ctx: *mut FulcrumMj, tau: *const f64, gripper_width_m: f64);
    fn fulcrum_mj_list_scene_objects(
        ctx: *const FulcrumMj,
        out: *mut SceneBodyPose,
        max_count: i32,
    ) -> i32;
    fn fulcrum_mj_nudge_body(
        ctx: *mut FulcrumMj,
        body_name: *const c_char,
        x: f64,
        y: f64,
        z: f64,
    ) -> i32;
}

pub const HOME_Q: [f64; 7] = [0.0, 0.25, 0.0, -1.85, 0.0, 1.04, 0.0];

pub struct MujocoBackend {
    ptr: *mut FulcrumMj,
    spec: RobotSpec,
    xml: String,
    realtime_scale: f64,
    pace_steps: u64,
}

unsafe impl Send for MujocoBackend {}

impl MujocoBackend {
    pub fn new(objects: &[SceneObjectSpec], dt_s: f64) -> Result<Self, String> {
        let xml = build_workcell_xml(objects, dt_s);
        let c_xml = CString::new(xml.as_str()).map_err(|e| e.to_string())?;
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe { fulcrum_mj_create_from_xml(c_xml.as_ptr(), err_buf.as_mut_ptr(), 512) };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string();
            return Err(format!("MuJoCo XML load failed: {msg}"));
        }

        let mut lim = FulcrumMjLimits::default();
        unsafe {
            fulcrum_mj_reset(ptr, HOME_Q.as_ptr(), 80);
            fulcrum_mj_get_limits(ptr, &mut lim);
        }

        let capsules: Vec<LinkCapsule> = (0..MAX_ARM_LINKS)
            .map(|i| LinkCapsule {
                link_index: i as u32,
                radius_m: lim.link_radius[i],
                p0_local: [0.0; 3],
                p1_local: [0.0; 3],
            })
            .collect();

        let spec = RobotSpec {
            name: "fulcrum_7dof_arm".to_string(),
            dof: MAX_ARM_DOF,
            control_dt_s: lim.dt,
            q_min: lim.q_min.to_vec(),
            q_max: lim.q_max.to_vec(),
            torque_limits_nm: lim.torque_limit.to_vec(),
            max_joint_vel_rad_s: vec![2.2, 2.2, 2.2, 2.2, 2.6, 2.6, 2.6],
            gripper_min_width_m: 0.0,
            gripper_max_width_m: 0.08,
            gripper_finger_length_m: 0.062,
            gripper_tip_overhang_m: 0.018,
            gripper_finger_half_thick_m: 0.006,
            gripper_palm_radius_m: 0.045,
            link_capsules: capsules,
            workspace_min_m: [0.22, -0.36, 0.0],
            workspace_max_m: [0.68, 0.36, 0.55],
        };
        spec.validate()?;

        Ok(Self {
            ptr,
            spec,
            xml,
            realtime_scale: 0.0,
            pace_steps: 0,
        })
    }

    /// Return the exact MJCF XML loaded into MuJoCo (for zero-drift live 3D viewer sync).
    pub fn model_xml(&self) -> &str {
        &self.xml
    }

    /// Optional real-time pacing (`0.0` = max speed, `1.0` = 1x wall-clock speed, `0.5` = 2x speed).
    pub fn set_realtime_scale(&mut self, scale: f64) {
        self.realtime_scale = scale.max(0.0);
        self.pace_steps = 0;
    }

    /// Ground-truth scene body inspector strictly for test assertions & live disturbance injection.
    pub fn inspect_scene_bodies(&self) -> Vec<SceneBodyPose> {
        let mut buf = [SceneBodyPose::default(); 64];
        let n = unsafe { fulcrum_mj_list_scene_objects(self.ptr, buf.as_mut_ptr(), 64) };
        buf[..(n.max(0) as usize)].to_vec()
    }

    /// Simulate a human physically sliding a tabletop object live (tests System 2 re-tracking).
    pub fn simulate_human_nudge(&mut self, obj_name: &str, xyz: [f64; 3]) -> Result<(), String> {
        let cname = CString::new(format!("obj_{obj_name}")).map_err(|e| e.to_string())?;
        let rc = unsafe { fulcrum_mj_nudge_body(self.ptr, cname.as_ptr(), xyz[0], xyz[1], xyz[2]) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("nudge failed for obj_{obj_name} (rc={rc})"))
        }
    }
}

impl Drop for MujocoBackend {
    fn drop(&mut self) {
        unsafe {
            fulcrum_mj_destroy(self.ptr);
        }
    }
}

impl RobotBackend for MujocoBackend {
    fn spec(&self) -> &RobotSpec {
        &self.spec
    }

    fn state(&self) -> ArmState {
        let mut raw = FulcrumMjState::default();
        unsafe {
            fulcrum_mj_get_state(self.ptr, &mut raw);
        }
        ArmState {
            timestamp_ns: (raw.timestamp_s * 1e9) as u64,
            q: raw.q.to_vec(),
            qdot: raw.qdot.to_vec(),
            jaw_width_m: raw.jaw_width_m,
        }
    }

    fn forward_kinematics(&self, q: &[f64]) -> KinematicsFrame {
        let mut raw = FulcrumMjFk::default();
        let mut q7 = [0.0f64; MAX_ARM_DOF];
        for (dst, &src) in q7.iter_mut().zip(q.iter()) {
            *dst = src;
        }
        unsafe {
            fulcrum_mj_fk(self.ptr, q7.as_ptr(), &mut raw);
        }
        let ee_pos = Vector3::new(raw.ee_pos[0], raw.ee_pos[1], raw.ee_pos[2]);
        let ee_rot = Matrix3::from_row_slice(&raw.ee_mat);
        let jac_p = DMatrix::from_row_slice(3, MAX_ARM_DOF, &raw.jp);
        let jac_r = DMatrix::from_row_slice(3, MAX_ARM_DOF, &raw.jr);

        // Build continuous link-to-link collision capsules directly from MuJoCo link positions & radii.
        let mut link_capsules = CapsuleSetSoA::default();
        for l in 0..(MAX_ARM_LINKS - 1) {
            let a = [
                raw.link_pos[3 * l] as f32,
                raw.link_pos[3 * l + 1] as f32,
                raw.link_pos[3 * l + 2] as f32,
            ];
            let b = [
                raw.link_pos[3 * (l + 1)] as f32,
                raw.link_pos[3 * (l + 1) + 1] as f32,
                raw.link_pos[3 * (l + 1) + 2] as f32,
            ];
            let r = raw.link_radius[l].max(raw.link_radius[l + 1]);
            link_capsules.push(a, b, r);
        }

        // Expose elbow/forearm link Jacobians (links 3..=6) for null-space obstacle repulsion.
        let mut link_points = Vec::with_capacity(4);
        for l in 3..=6 {
            let pos = Vector3::new(
                raw.link_pos[3 * l],
                raw.link_pos[3 * l + 1],
                raw.link_pos[3 * l + 2],
            );
            let off = l * 3 * MAX_ARM_DOF;
            let jac = DMatrix::from_row_slice(3, MAX_ARM_DOF, &raw.link_jacp[off..off + 21]);
            link_points.push((l as u32, pos, jac));
        }

        KinematicsFrame {
            ee_pos,
            ee_rot,
            jac_p,
            jac_r,
            link_capsules,
            link_points,
        }
    }

    fn dynamics(&self, q: &[f64], qdot: &[f64]) -> (DMatrix<f64>, DVector<f64>) {
        let mut q7 = [0.0; MAX_ARM_DOF];
        let mut qd7 = [0.0; MAX_ARM_DOF];
        for i in 0..MAX_ARM_DOF.min(q.len()) {
            q7[i] = q[i];
            qd7[i] = qdot[i];
        }
        let mut m_buf = [0.0; MAX_ARM_DOF * MAX_ARM_DOF];
        let mut h_buf = [0.0; MAX_ARM_DOF];
        unsafe {
            fulcrum_mj_dynamics(
                self.ptr,
                q7.as_ptr(),
                qd7.as_ptr(),
                m_buf.as_mut_ptr(),
                h_buf.as_mut_ptr(),
            );
        }
        (
            DMatrix::from_row_slice(MAX_ARM_DOF, MAX_ARM_DOF, &m_buf),
            DVector::from_column_slice(&h_buf),
        )
    }

    fn step_torque(&mut self, tau_nm: &[f64], gripper_width_m: f64) {
        let mut t7 = [0.0; MAX_ARM_DOF];
        for i in 0..MAX_ARM_DOF.min(tau_nm.len()) {
            t7[i] = tau_nm[i];
        }
        unsafe {
            fulcrum_mj_step_torque(self.ptr, t7.as_ptr(), gripper_width_m);
        }
        if self.realtime_scale > 0.0 {
            self.pace_steps += 1;
            if self.pace_steps % 4 == 0 {
                let us = (4.0 * self.spec.control_dt_s * 1_000_000.0 * self.realtime_scale) as u64;
                if us > 0 {
                    std::thread::sleep(std::time::Duration::from_micros(us));
                }
            }
        }
    }

    /// Synthesize unlabeled 3D surface point cloud + unlabeled foreground clusters (zero object names!)
    /// and feed directly into System 2 `WorldMemory::tick()`.
    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud_scratch: &mut PointCloudSoA) {
        let bodies = self.inspect_scene_bodies();
        cloud_scratch.clear();
        let mut clusters = Vec::with_capacity(bodies.len());
        let step = mem.cfg.voxel_size_m.max(0.005);

        for b in &bodies {
            let mut pts = 0u32;
            let nx = ((2.0 * b.half_extents[0] / step).ceil() as i32).max(2);
            let ny = ((2.0 * b.half_extents[1] / step).ceil() as i32).max(2);
            let nz = ((2.0 * b.half_extents[2] / step).ceil() as i32).max(2);
            for ix in 0..=nx {
                let lx = -b.half_extents[0] + 2.0 * b.half_extents[0] * (ix as f32 / nx as f32);
                for iy in 0..=ny {
                    let ly = -b.half_extents[1] + 2.0 * b.half_extents[1] * (iy as f32 / ny as f32);
                    for iz in 0..=nz {
                        if ix > 0 && ix < nx && iy > 0 && iy < ny && iz > 0 && iz < nz {
                            continue;
                        }
                        let lz =
                            -b.half_extents[2] + 2.0 * b.half_extents[2] * (iz as f32 / nz as f32);
                        let off = rotate_vec_by_quat(b.quat, [lx, ly, lz]);
                        cloud_scratch.push([
                            b.center[0] + off[0],
                            b.center[1] + off[1],
                            b.center[2] + off[2],
                        ]);
                        pts += 1;
                    }
                }
            }
            clusters.push(ObservedCluster {
                centroid: b.center,
                half_extents: b.half_extents,
                quat: Some(b.quat),
                point_count: pts,
            });
        }

        mem.esdf.set_table_z(0.0);
        let now_ns = self.state().timestamp_ns;
        mem.tick(cloud_scratch, &clusters, now_ns, None);
    }
}
