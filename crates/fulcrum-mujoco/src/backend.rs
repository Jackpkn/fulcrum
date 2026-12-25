//! DOF-generic Rust `RobotBackend` over direct MuJoCo C-API (`mj_bridge.c`).
//!
//! Auto-discovers joint count (1..=8 DoF), actuators, moving gripper fingers, multi-geom
//! collision capsules (including mesh AABBs for wrist upper housing & wide palm), and
//! wrist/finger dimensions directly from `mjModel` — zero hardcoded robot parameters.

use crate::depth_sensor::{CameraImage, CameraStream, Capture, DepthSensor};
use crate::helper::{
    Helper, HelperAudit, HelperSetup, SecondArm, park_second_arm, with_second_panda,
};
use crate::scene::{
    RobotPreset, SceneObjectSpec, SceneParts, build_workcell_xml_for, build_workcell_xml_full,
    default_home_q,
};
use crate::scene_extras::SceneExtras;
use fulcrum_control::{ArmState, KinematicsFrame, RobotBackend};
use fulcrum_memory::by_colour::ColourView;
use fulcrum_memory::eyes::{Eyes, Seen};
use fulcrum_memory::own_shell::drop_own_shell;
use fulcrum_memory::{
    DepthPerceptionConfig, ObjectRegistry, ObservedCluster, VisibilityGrid, WorldMemory,
    perceive_with_signs, rotate_vec_by_quat,
};
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA};
use fulcrum_types::{
    LinkCapsule, MAX_DOF, MAX_LINK_CAPSULES, RobotSpec, SpatialConfig, VisibilityState,
};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::io::Write;
use std::os::raw::c_char;
use std::path::Path;
use std::sync::{Arc, Mutex};

const MAX_CHAIN_BODIES: usize = 16;

#[repr(C)]
struct FulcrumMj {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FulcrumMjState {
    timestamp_s: f64,
    dof: i32,
    _pad: i32,
    q: [f64; MAX_DOF],
    qdot: [f64; MAX_DOF],
    jaw_width_m: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FulcrumMjWorldCapsule {
    ax: f32,
    ay: f32,
    az: f32,
    bx: f32,
    by: f32,
    bz: f32,
    rad: f32,
    group: u16,
    is_finger: u8,
    _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FulcrumMjFk {
    ee_pos: [f64; 3],
    ee_mat: [f64; 9],
    dof: i32,
    n_capsules: i32,
    n_repulse_links: i32,
    _pad: i32,
    jp: [f64; 3 * MAX_DOF],
    jr: [f64; 3 * MAX_DOF],
    capsules: [FulcrumMjWorldCapsule; MAX_LINK_CAPSULES],
    repulse_link_idx: [i32; MAX_CHAIN_BODIES],
    repulse_pos: [f64; MAX_CHAIN_BODIES * 3],
    repulse_jacp: [f64; MAX_CHAIN_BODIES * 3 * MAX_DOF],
}

impl Default for FulcrumMjFk {
    fn default() -> Self {
        Self {
            ee_pos: [0.0; 3],
            ee_mat: [0.0; 9],
            dof: 0,
            n_capsules: 0,
            n_repulse_links: 0,
            _pad: 0,
            jp: [0.0; 3 * MAX_DOF],
            jr: [0.0; 3 * MAX_DOF],
            capsules: [FulcrumMjWorldCapsule::default(); MAX_LINK_CAPSULES],
            repulse_link_idx: [0; MAX_CHAIN_BODIES],
            repulse_pos: [0.0; MAX_CHAIN_BODIES * 3],
            repulse_jacp: [0.0; MAX_CHAIN_BODIES * 3 * MAX_DOF],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FulcrumMjCapsuleMeta {
    body_index: i32,
    body_group: u16,
    is_finger: u8,
    _pad: u8,
    radius_m: f32,
    p0_local: [f32; 3],
    p1_local: [f32; 3],
    name: [c_char; 20],
}

impl Default for FulcrumMjCapsuleMeta {
    fn default() -> Self {
        Self {
            body_index: 0,
            body_group: 0,
            is_finger: 0,
            _pad: 0,
            radius_m: 0.0,
            p0_local: [0.0; 3],
            p1_local: [0.0; 3],
            name: [0; 20],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FulcrumMjLimits {
    dof: i32,
    n_capsules: i32,
    dt: f64,
    q_min: [f64; MAX_DOF],
    q_max: [f64; MAX_DOF],
    torque_limit: [f64; MAX_DOF],
    gripper_min_width_m: f64,
    gripper_max_width_m: f64,
    gripper_finger_length_m: f64,
    gripper_tip_overhang_m: f64,
    gripper_finger_half_thick_m: f64,
    gripper_palm_radius_m: f64,
    wrist_length_m: f64,
    palm_half_width_m: f64,
    base_pos: [f64; 3],
    max_reach_m: f64,
    capsules: [FulcrumMjCapsuleMeta; MAX_LINK_CAPSULES],
    joint_sweep_radius_m: [f64; MAX_DOF],
    joint_ee_radius_m: [f64; MAX_DOF],
}

impl Default for FulcrumMjLimits {
    fn default() -> Self {
        Self {
            dof: 0,
            n_capsules: 0,
            dt: 0.0,
            q_min: [0.0; MAX_DOF],
            q_max: [0.0; MAX_DOF],
            torque_limit: [0.0; MAX_DOF],
            gripper_min_width_m: 0.0,
            gripper_max_width_m: 0.0,
            gripper_finger_length_m: 0.0,
            gripper_tip_overhang_m: 0.0,
            gripper_finger_half_thick_m: 0.0,
            gripper_palm_radius_m: 0.0,
            wrist_length_m: 0.0,
            palm_half_width_m: 0.0,
            base_pos: [0.0; 3],
            max_reach_m: 0.0,
            capsules: [FulcrumMjCapsuleMeta::default(); MAX_LINK_CAPSULES],
            joint_sweep_radius_m: [0.0; MAX_DOF],
            joint_ee_radius_m: [0.0; MAX_DOF],
        }
    }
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
    fn fulcrum_mj_create_from_xml(
        xml: *const c_char,
        ee_site_name: *const c_char,
        err_buf: *mut c_char,
        err_len: i32,
    ) -> *mut FulcrumMj;
    fn fulcrum_mj_create_from_path(
        xml_path: *const c_char,
        ee_site_name: *const c_char,
        err_buf: *mut c_char,
        err_len: i32,
    ) -> *mut FulcrumMj;
    fn fulcrum_mj_destroy(ctx: *mut FulcrumMj);
    fn fulcrum_mj_reset(ctx: *mut FulcrumMj, q_init: *const f64, n_q: i32, settle_steps: i32);
    fn fulcrum_mj_get_limits(ctx: *const FulcrumMj, out: *mut FulcrumMjLimits);
    fn fulcrum_mj_get_state(ctx: *const FulcrumMj, out: *mut FulcrumMjState);
    fn fulcrum_mj_fk_capsules(
        ctx: *mut FulcrumMj,
        q: *const f64,
        ee_pos_out: *mut f64,
        ee_mat_out: *mut f64,
        caps_out: *mut FulcrumMjWorldCapsule,
    ) -> i32;
    fn fulcrum_mj_fk(ctx: *mut FulcrumMj, q: *const f64, out: *mut FulcrumMjFk);
    fn fulcrum_mj_layout(
        ctx: *const FulcrumMj,
        arm_qpos_adr: *mut i32,
        finger_qpos_adr: *mut i32,
    ) -> i32;
    fn fulcrum_mj_set_fingers(ctx: *mut FulcrumMj, finger_q: *const f64);
    fn fulcrum_mj_sync_qpos(ctx: *mut FulcrumMj, qpos: *const f64, nq: i32) -> i32;
    fn fulcrum_mj_dynamics(
        ctx: *mut FulcrumMj,
        q: *const f64,
        qdot: *const f64,
        out_m: *mut f64,
        out_h: *mut f64,
    );
    fn fulcrum_mj_live_kin_and_dyn(
        ctx: *mut FulcrumMj,
        out_state: *mut FulcrumMjState,
        out_fk: *mut FulcrumMjFk,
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
    fn fulcrum_mj_nudge_body_pose(
        ctx: *mut FulcrumMj,
        body_name: *const c_char,
        x: f64,
        y: f64,
        z: f64,
        yaw_rad: f64,
    ) -> i32;
    fn fulcrum_mj_get_joint_qpos(ctx: *const FulcrumMj, joint_name: *const c_char) -> f64;
    fn fulcrum_mj_count_beads_in_region(
        ctx: *const FulcrumMj,
        cx: f64,
        cy: f64,
        radius_m: f64,
        max_z: f64,
    ) -> i32;
    fn fulcrum_mj_render_depth_raycast(
        ctx: *const FulcrumMj,
        cam_name: *const c_char,
        width: i32,
        height: i32,
        out_depth: *mut f32,
        out_fx: *mut f32,
        out_fy: *mut f32,
        out_cx: *mut f32,
        out_cy: *mut f32,
        out_cam_pos: *mut f32,
        out_cam_rot: *mut f32,
        out_rgba: *mut f32,
    ) -> i32;
    fn fulcrum_mj_body_pose(ctx: *const FulcrumMj, body: *const c_char, out: *mut f64) -> i32;
    fn fulcrum_mj_set_friction(ctx: *mut FulcrumMj, body: *const c_char, mu: f64) -> i32;
    fn fulcrum_mj_robot_touches(ctx: *const FulcrumMj, body: *const c_char) -> i32;
    fn fulcrum_mj_push_force(ctx: *const FulcrumMj, name: *mut *const c_char) -> f64;
    fn fulcrum_mj_set_qpos(ctx: *mut FulcrumMj, qpos: *const f64, nq: i32) -> i32;
    fn fulcrum_mj_get_qpos(ctx: *const FulcrumMj, out: *mut f64, max_count: i32) -> i32;
    fn fulcrum_mj_place_joint(
        ctx: *mut FulcrumMj,
        joint: *const c_char,
        actuator: *const c_char,
        q: f64,
    ) -> i32;
    fn fulcrum_mj_set_target(ctx: *mut FulcrumMj, actuator: *const c_char, value: f64) -> i32;
    fn fulcrum_mj_get_joint_qvel(ctx: *const FulcrumMj, joint: *const c_char) -> f64;
    fn fulcrum_mj_tree_gap(ctx: *const FulcrumMj, root: *const c_char, cap_m: f64) -> f64;
    fn fulcrum_mj_list_fixed_cameras(
        ctx: *const FulcrumMj,
        out_names: *mut [c_char; 32],
        max_count: i32,
    ) -> i32;
}

pub const HOME_Q: [f64; 7] = [0.0, -0.35, 0.0, -2.15, 0.0, 1.80, 0.7854];

/// Perception source feeding System 2 `WorldMemory`:
/// - `DepthRaycast`: 100% real calibrated pinhole depth cameras (`mj_multiRay`) + C11/NEON
///   robot-capsule subtraction + table estimation + PCA 3D clustering (ZERO body-pose peeking!).
/// - `SimOracle`: fast direct body surface sampling (for rapid CI unit tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerceptionMode {
    SimOracle,
    DepthRaycast,
}

/// Pose log for offline rendering; see `MujocoBackend::record_to`.
struct Recorder {
    out: std::io::BufWriter<std::fs::File>,
    steps: u64,
    /// Bodies that no joint moves but a person may.
    clamped: Vec<String>,
}

pub struct MujocoBackend {
    ptr: *mut FulcrumMj,
    spec: RobotSpec,
    xml: String,
    realtime_scale: f64,
    pace_steps: u64,
    recorder: Option<Recorder>,
    perception_mode: PerceptionMode,
    pub(crate) sensor: DepthSensor,
    pub(crate) stream: CameraStream,
    pub(crate) camera: CameraImage,
    pub(crate) eyes: Option<Arc<Eyes>>,
    /// What the eyes saw in the newest pictures and when those were taken.
    pub(crate) last_look: Mutex<(u64, Vec<Seen>)>,
    has_particles: bool,
    /// Only these world cameras are used, when set (e.g. to test a workcell with a single camera).
    cameras: Option<Vec<String>>,
    helper: Option<Box<Helper>>,
}

unsafe impl Send for MujocoBackend {}

/// How far the hand may drift from an inspected view and still count as being there.
const INSPECTED_VIEW_M: f64 = 0.04;

/// Empty shadow map over the workspace.
pub(crate) fn workspace_grid(spec: &RobotSpec, cfg: &SpatialConfig) -> VisibilityGrid {
    let lo = spec.workspace_min_m.map(|v| v as f32);
    let hi = spec.workspace_max_m.map(|v| v as f32);
    // The workspace box and voxel size are validated at startup; failure is an invariant violation,
    // not a runtime condition to skip.
    VisibilityGrid::new(lo, hi, cfg.voxel_size_m, cfg.tracking_max_age_ns)
        .expect("validated workspace box and voxel size")
}

/// Centre and radius of a ball around the held object.
pub(crate) fn held_ball(objects: &ObjectRegistry) -> Option<([f32; 3], f32)> {
    objects
        .active_slots()
        .iter()
        .find(|s| s.visibility == VisibilityState::HeldByGripper as u8)
        .map(|s| {
            (
                s.pos_world,
                s.half_extents.iter().map(|h| h * h).sum::<f32>().sqrt(),
            )
        })
}

fn cname(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|e| e.to_string())
}

fn convert_fk(raw: &FulcrumMjFk) -> KinematicsFrame {
    let dof = raw.dof.max(1) as usize;
    let ee_pos = Vector3::new(raw.ee_pos[0], raw.ee_pos[1], raw.ee_pos[2]);
    let ee_rot = Matrix3::from_row_slice(&raw.ee_mat);
    let jac_p = DMatrix::from_row_slice(3, dof, &raw.jp[..(3 * dof)]);
    let jac_r = DMatrix::from_row_slice(3, dof, &raw.jr[..(3 * dof)]);

    let mut link_capsules = CapsuleSetSoA::default();
    let n_caps = (raw.n_capsules.max(0) as usize).min(MAX_LINK_CAPSULES);
    for c in raw.capsules.iter().take(n_caps) {
        link_capsules.push_tagged(
            [c.ax, c.ay, c.az],
            [c.bx, c.by, c.bz],
            c.rad,
            c.group,
            c.is_finger != 0,
        );
    }

    let n_rep = (raw.n_repulse_links.max(0) as usize).min(MAX_CHAIN_BODIES);
    let mut link_points = Vec::with_capacity(n_rep);
    for r in 0..n_rep {
        let pos = Vector3::new(
            raw.repulse_pos[3 * r],
            raw.repulse_pos[3 * r + 1],
            raw.repulse_pos[3 * r + 2],
        );
        let off = r * 3 * dof;
        let jac = DMatrix::from_row_slice(3, dof, &raw.repulse_jacp[off..off + 3 * dof]);
        link_points.push((raw.repulse_link_idx[r] as u32, pos, jac));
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

impl MujocoBackend {
    /// Load default real 7-DoF Franka Emika Panda Menagerie robot with tabletop objects.
    pub fn new(objects: &[SceneObjectSpec], dt_s: f64) -> Result<Self, String> {
        Self::new_with_preset(RobotPreset::FrankaPanda, objects, dt_s)
    }

    /// Load a specific robot preset (`FrankaPanda` 7-DoF, `Ur6Dof` 6-DoF, or `Capsule7Dof`).
    pub fn new_with_preset(
        preset: RobotPreset,
        objects: &[SceneObjectSpec],
        dt_s: f64,
    ) -> Result<Self, String> {
        let xml = build_workcell_xml_for(preset, objects, dt_s);
        let home_q = default_home_q(preset);
        let name = match preset {
            RobotPreset::FrankaPanda => "franka_emika_panda",
            RobotPreset::Ur6Dof => "ur_6dof_arm",
            RobotPreset::Capsule7Dof => "capsule_7dof_arm",
        };
        Self::from_xml_str(name, &xml, "ee_tip", &home_q)
    }

    /// Load a full benchmark workcell with arbitrary object yaws + drawer/pouring extras.
    pub fn new_benchmark(
        preset: RobotPreset,
        objects: &[SceneObjectSpec],
        yaws_rad: &[f64],
        extras: &SceneExtras,
        dt_s: f64,
    ) -> Result<Self, String> {
        let xml = build_workcell_xml_full(preset, objects, yaws_rad, extras, dt_s);
        let home_q = default_home_q(preset);
        let name = match preset {
            RobotPreset::FrankaPanda => "franka_emika_panda",
            RobotPreset::Ur6Dof => "ur_6dof_arm",
            RobotPreset::Capsule7Dof => "capsule_7dof_arm",
        };
        let mut backend = Self::from_xml_str(name, &xml, "ee_tip", &home_q)?;
        backend.has_particles = extras.pour.is_some_and(|p| p.n_beads > 0);
        Ok(backend)
    }

    /// Load ANY external MuJoCo MJCF file on disk (auto-discovers DOF, links, wrist & fingers!).
    pub fn from_xml_path(xml_path: &Path, ee_site: &str, home_q: &[f64]) -> Result<Self, String> {
        let c_path =
            CString::new(xml_path.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let c_site = CString::new(ee_site).map_err(|e| e.to_string())?;
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe {
            fulcrum_mj_create_from_path(c_path.as_ptr(), c_site.as_ptr(), err_buf.as_mut_ptr(), 512)
        };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string();
            return Err(format!("MuJoCo XML load failed: {msg}"));
        }
        let xml = std::fs::read_to_string(xml_path).unwrap_or_default();
        let name = xml_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom_mujoco_robot");
        Self::finish_init(ptr, name, xml, home_q)
    }

    /// Kinematic mirror of any MuJoCo robot model (e.g. a robosuite/LIBERO scene), rooted at `ee_site`.
    /// A copy of the scene used only for the kinematics of the arm that carries `ee_site`.
    pub(crate) fn mirror_of(xml: &str, ee_site: &str) -> Result<Self, String> {
        let home = default_home_q(RobotPreset::FrankaPanda);
        Self::from_xml_str("helper_mirror", xml, ee_site, &home)
    }

    /// Panda workcell with any extra scene parts and, if wanted, a second Panda with a working gripper
    /// whose joints and names start with `h_`.
    pub fn new_workcell(
        parts: &SceneParts,
        second_arm: Option<SecondArm>,
        dt_s: f64,
    ) -> Result<Self, String> {
        let mut xml = parts.panda_xml(dt_s)?;
        if let Some(arm) = second_arm {
            xml = with_second_panda(&xml, arm)?;
        }
        let home = default_home_q(RobotPreset::FrankaPanda);
        let mut mj = Self::from_xml_str("franka_emika_panda", &xml, "ee_tip", &home)?;
        if second_arm.is_some() {
            park_second_arm(&mut mj, &home)?;
        }
        Ok(mj)
    }

    /// Panda scene with a second Panda that holds a camera for the first (see `helper.rs`).
    pub fn new_with_helper(
        objects: &[SceneObjectSpec],
        yaws_rad: &[f64],
        extras: &SceneExtras,
        dt_s: f64,
        setup: HelperSetup,
    ) -> Result<Self, String> {
        let one =
            build_workcell_xml_full(RobotPreset::FrankaPanda, objects, yaws_rad, extras, dt_s);
        let xml = with_second_panda(
            &one,
            SecondArm {
                base: setup.base,
                yaw_rad: setup.base_yaw_rad,
                gripper: false,
            },
        )?;
        let home = default_home_q(RobotPreset::FrankaPanda);
        let mut main = Self::from_xml_str("franka_emika_panda", &xml, "ee_tip", &home)?;
        let helper = Helper::new(&main, setup)?;
        helper.place(&mut main)?;
        main.helper = Some(Box::new(helper));
        Ok(main)
    }

    /// Independent record of the two arms' true distance and the helper's moves.
    pub fn helper_audit(&self) -> Option<HelperAudit> {
        self.helper.as_ref().map(|h| h.audit())
    }

    /// Camera poses the helper can hold safely.
    pub fn helper_views(&self) -> usize {
        self.helper.as_ref().map_or(0, |h| h.views())
    }

    pub(crate) fn place_joint(&mut self, joint: &str, motor: &str, q: f64) -> Result<(), String> {
        let (j, a) = (cname(joint)?, cname(motor)?);
        match unsafe { fulcrum_mj_place_joint(self.ptr, j.as_ptr(), a.as_ptr(), q) } {
            0 => Ok(()),
            _ => Err(format!("no joint {joint} with motor {motor}")),
        }
    }

    /// Set the target of a named motor.
    pub fn set_target(&mut self, motor: &str, value: f64) {
        let a = cname(motor).expect("motor name");
        let rc = unsafe { fulcrum_mj_set_target(self.ptr, a.as_ptr(), value) };
        assert_eq!(rc, 0, "motor {motor} is missing");
    }

    pub(crate) fn joint_velocity(&self, joint: &str) -> f64 {
        let j = cname(joint).expect("joint name");
        unsafe { fulcrum_mj_get_joint_qvel(self.ptr, j.as_ptr()) }
    }

    pub(crate) fn joint_position(&self, joint: &str) -> f64 {
        let j = cname(joint).expect("joint name");
        unsafe { fulcrum_mj_get_joint_qpos(self.ptr, j.as_ptr()) }
    }

    pub(crate) fn tree_gap(&self, root: &str, cap_m: f64) -> f64 {
        let r = cname(root).expect("body name");
        unsafe { fulcrum_mj_tree_gap(self.ptr, r.as_ptr(), cap_m) }
    }

    pub fn from_xml(name: &str, xml: &str, ee_site: &str) -> Result<Self, String> {
        Self::from_xml_str(name, xml, ee_site, &[])
    }

    /// `(arm joint qpos addresses, finger slide qpos addresses)` in the source model's `qpos`.
    pub fn qpos_layout(&self) -> (Vec<usize>, Vec<usize>) {
        let mut arm = [0i32; MAX_DOF];
        let mut fingers = [0i32; 2];
        let n_f = unsafe { fulcrum_mj_layout(self.ptr, arm.as_mut_ptr(), fingers.as_mut_ptr()) };
        let to_usize = |v: &[i32]| v.iter().map(|&a| a.max(0) as usize).collect();
        (
            to_usize(&arm[..self.spec.dof]),
            to_usize(&fingers[..(n_f.max(0) as usize).min(2)]),
        )
    }

    /// True world pose of any body: position and quaternion (w first).
    pub fn body_pose(&self, body: &str) -> Option<([f64; 3], [f64; 4])> {
        let b = cname(body).ok()?;
        let mut o = [0.0; 7];
        let rc = unsafe { fulcrum_mj_body_pose(self.ptr, b.as_ptr(), o.as_mut_ptr()) };
        (rc == 0).then(|| ([o[0], o[1], o[2]], [o[3], o[4], o[5], o[6]]))
    }

    /// Whether an arm touches this body or anything attached to it.
    pub fn robot_touches(&self, body: &str) -> bool {
        cname(body).is_ok_and(|b| unsafe { fulcrum_mj_robot_touches(self.ptr, b.as_ptr()) } == 1)
    }

    /// Largest force (N) with which the robot, or the thing it holds, presses on anything else but the table,
    /// and on what.
    pub fn push_force(&self) -> (f64, &str) {
        let mut name = std::ptr::null();
        let force = unsafe { fulcrum_mj_push_force(self.ptr, &mut name) };
        assert!(force >= 0.0, "no fingers or no memory to tell the force");
        if name.is_null() {
            return (force, "");
        }
        // The model owns its names for as long as `self` lives.
        let name = unsafe { CStr::from_ptr(name) };
        (force, name.to_str().unwrap_or(""))
    }

    /// Sliding friction of a body against everything it touches, the fingers included.
    pub fn set_friction(&mut self, body: &str, mu: f64) -> Result<(), String> {
        let b = cname(body)?;
        match unsafe { fulcrum_mj_set_friction(self.ptr, b.as_ptr(), mu) } {
            0 => Ok(()),
            _ => Err(format!("no body {body}")),
        }
    }

    pub fn set_joint(&mut self, joint: &str, q: f64) -> Result<(), String> {
        let j = cname(joint)?;
        match unsafe { fulcrum_mj_place_joint(self.ptr, j.as_ptr(), std::ptr::null(), q) } {
            0 => Ok(()),
            _ => Err(format!("no joint {joint}")),
        }
    }

    pub fn set_qpos(&mut self, qpos: &[f64]) -> Result<(), String> {
        let n = i32::try_from(qpos.len()).map_err(|e| e.to_string())?;
        match unsafe { fulcrum_mj_set_qpos(self.ptr, qpos.as_ptr(), n) } {
            0 => Ok(()),
            _ => Err(format!("{n} joint values do not fit this scene")),
        }
    }

    /// The whole joint state of the scene.
    pub fn qpos(&self) -> Vec<f64> {
        let n = unsafe { fulcrum_mj_get_qpos(self.ptr, std::ptr::null_mut(), 0) };
        let mut q = vec![0.0; n.max(0) as usize];
        unsafe { fulcrum_mj_get_qpos(self.ptr, q.as_mut_ptr(), n) };
        q
    }

    /// Finger slide positions used by later capsule evaluations (one value per finger).
    pub fn set_finger_qpos(&mut self, finger_q: &[f64]) {
        let mut buf = [0.0f64; 2];
        for (d, &v) in buf.iter_mut().zip(finger_q) {
            *d = v;
        }
        unsafe { fulcrum_mj_set_fingers(self.ptr, buf.as_ptr()) };
    }

    /// Full live joint state (platform the arm rides on, objects); `false` if its length is not the model's nq.
    pub fn sync_qpos(&mut self, qpos: &[f64]) -> bool {
        let n = i32::try_from(qpos.len()).unwrap_or(-1);
        unsafe { fulcrum_mj_sync_qpos(self.ptr, qpos.as_ptr(), n) == 0 }
    }

    fn from_xml_str(name: &str, xml: &str, ee_site: &str, home_q: &[f64]) -> Result<Self, String> {
        let c_xml = CString::new(xml).map_err(|e| e.to_string())?;
        let c_site = CString::new(ee_site).map_err(|e| e.to_string())?;
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe {
            fulcrum_mj_create_from_xml(c_xml.as_ptr(), c_site.as_ptr(), err_buf.as_mut_ptr(), 512)
        };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string();
            return Err(format!("MuJoCo XML load failed: {msg}"));
        }
        Self::finish_init(ptr, name, xml.to_string(), home_q)
    }

    fn finish_init(
        ptr: *mut FulcrumMj,
        name: &str,
        xml: String,
        home_q: &[f64],
    ) -> Result<Self, String> {
        let mut lim = FulcrumMjLimits::default();
        unsafe {
            fulcrum_mj_reset(ptr, home_q.as_ptr(), home_q.len() as i32, 80);
            fulcrum_mj_get_limits(ptr, &mut lim);
        }

        let dof = (lim.dof.max(1) as usize).min(MAX_DOF);
        let n_caps = (lim.n_capsules.max(0) as usize).min(MAX_LINK_CAPSULES);
        let capsules: Vec<LinkCapsule> = (0..n_caps)
            .map(|i| {
                let cm = lim.capsules[i];
                let mut name_bytes = [0u8; 20];
                for (dst, &src) in name_bytes.iter_mut().zip(cm.name.iter()) {
                    *dst = src as u8;
                }
                LinkCapsule {
                    link_index: i as u32,
                    body_group: cm.body_group,
                    is_finger: cm.is_finger,
                    _pad: 0,
                    radius_m: cm.radius_m,
                    p0_local: cm.p0_local,
                    p1_local: cm.p1_local,
                    name: name_bytes,
                }
            })
            .collect();

        let r = lim.max_reach_m;
        if !(r.is_finite() && r > 0.05) {
            return Err(format!("invalid kinematic reach from MuJoCo model: {r}"));
        }
        let bp = lim.base_pos;
        let spec = RobotSpec {
            name: name.to_string(),
            dof,
            control_dt_s: lim.dt,
            q_min: lim.q_min[..dof].to_vec(),
            q_max: lim.q_max[..dof].to_vec(),
            torque_limits_nm: lim.torque_limit[..dof].to_vec(),
            max_joint_vel_rad_s: vec![2.4; dof],
            gripper_min_width_m: lim.gripper_min_width_m,
            gripper_max_width_m: lim.gripper_max_width_m,
            gripper_finger_length_m: lim.gripper_finger_length_m,
            gripper_tip_overhang_m: lim.gripper_tip_overhang_m,
            gripper_finger_half_thick_m: lim.gripper_finger_half_thick_m,
            gripper_palm_radius_m: lim.gripper_palm_radius_m,
            wrist_length_m: lim.wrist_length_m,
            palm_half_width_m: lim.palm_half_width_m,
            link_capsules: capsules,
            joint_sweep_radius_m: lim.joint_sweep_radius_m[..dof].to_vec(),
            joint_ee_radius_m: lim.joint_ee_radius_m[..dof].to_vec(),
            workspace_min_m: [bp[0] + 0.22 * r, bp[1] - 0.42 * r, bp[2]],
            workspace_max_m: [bp[0] + 0.78 * r, bp[1] + 0.42 * r, bp[2] + 0.66 * r],
        };
        spec.validate()?;

        Ok(Self {
            ptr,
            spec,
            xml,
            realtime_scale: 0.0,
            pace_steps: 0,
            recorder: None,
            perception_mode: PerceptionMode::SimOracle,
            sensor: DepthSensor::default(),
            stream: CameraStream::default(),
            camera: CameraImage::default(),
            eyes: None,
            last_look: Mutex::new((u64::MAX, Vec::new())),
            has_particles: false,
            cameras: None,
            helper: None,
        })
    }

    /// Integrate depth frames into sparse occlusion-shadow memory over the monitored workspace box.
    fn update_visibility(
        &self,
        mem: &mut WorldMemory,
        frames: &[(Vec<f32>, DepthCameraSpec)],
        robot_caps: &CapsuleSetSoA,
        now_ns: u64,
    ) {
        if mem.visibility.is_none() {
            mem.visibility = Some(workspace_grid(&self.spec, &mem.cfg));
        }
        let sigma = mem.cfg.tracking_sigma_m;
        if let Some(vis) = mem.visibility.as_mut() {
            vis.inspecting = mem.inspect_anchor.is_some();
            let cam_frames: Vec<(&[f32], DepthCameraSpec)> =
                frames.iter().map(|(d, c)| (d.as_slice(), *c)).collect();
            let payload = held_ball(&mem.objects);
            vis.update_shadows(&mem.esdf, &cam_frames, robot_caps, payload, sigma, now_ns);
        }
    }

    pub fn model_xml(&self) -> &str {
        &self.xml
    }

    /// Write the arm and object poses to `path` (JSON lines, 30 per simulated second) so a run can
    /// be rendered afterwards. The first line is the scene XML.
    pub fn record_to(&mut self, path: &Path) -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(out, "{}", serde_json::json!({ "xml": self.model_xml() }))?;
        // Joint positions do not tell where a clamped thing is that somebody has moved.
        let clamped = self.xml.split("<body name=\"").skip(1);
        let clamped = clamped.filter(|b| {
            let tag = b.split('>').next();
            tag.is_some_and(|t| t.contains("mocap=\"true\""))
        });
        let clamped = clamped.filter_map(|b| b.split('"').next().map(String::from));
        let clamped = clamped.collect();
        self.recorder = Some(Recorder {
            out,
            steps: 0,
            clamped,
        });
        Ok(())
    }

    fn record_frame(&mut self) {
        let Some(mut rec) = self.recorder.take() else {
            return;
        };
        let every = (1.0 / (30.0 * self.spec.control_dt_s)).round() as u64;
        rec.steps += 1;
        let written = if rec.steps % every.max(1) == 0 {
            let st = self.state();
            let objects: Vec<_> = self
                .inspect_scene_bodies()
                .iter()
                .map(|b| serde_json::json!({"name": b.name_str(), "pos": b.center, "quat": b.quat}))
                .collect();
            let mut frame =
                serde_json::json!({"q": st.q, "jaw": st.jaw_width_m, "objects": objects});
            frame["qpos"] = serde_json::json!(self.qpos());
            let clamped = rec.clamped.iter();
            let clamped = clamped.filter_map(|n| Some((n.clone(), self.body_pose(n)?)));
            frame["clamped"] = serde_json::json!(clamped.collect::<BTreeMap<_, _>>());
            if let Some(h) = &self.helper {
                frame["helper_q"] = serde_json::json!(h.joints(self));
            }
            writeln!(rec.out, "{frame}")
        } else {
            Ok(())
        };
        match written {
            Ok(()) => self.recorder = Some(rec),
            Err(e) => eprintln!("recording stopped: {e}"),
        }
    }

    pub fn set_realtime_scale(&mut self, scale: f64) {
        self.realtime_scale = scale.max(0.0);
        self.pace_steps = 0;
    }

    pub fn set_perception_mode(&mut self, mode: PerceptionMode) {
        self.perception_mode = mode;
    }

    pub fn use_cameras(&mut self, names: &[&str]) {
        self.cameras = Some(names.iter().map(|n| n.to_string()).collect());
    }

    pub fn set_depth_noise_m(&mut self, sigma_m: f32) {
        self.sensor.noise_m = sigma_m.max(0.0);
    }

    /// Give every depth camera these errors.
    pub fn set_depth_sensor(&mut self, sensor: DepthSensor) {
        self.sensor = sensor;
        self.stream = CameraStream::default();
    }

    /// Size of the fixed cameras' pictures and whether they have colour.
    /// Give the size before the eyes.
    pub fn set_camera_image(&mut self, camera: CameraImage) {
        self.camera = camera;
        self.eyes = None;
        self.stream = CameraStream::default();
    }

    /// Let the learned eyes say which pixels belong together. They need colour pictures.
    pub fn set_eyes(&mut self, eyes: Option<Arc<Eyes>>) -> Result<(), String> {
        let CameraImage {
            width,
            height,
            colour,
        } = self.camera;
        if let Some(e) = &eyes
            && !(colour && e.accepts(width as usize, height as usize))
        {
            return Err(format!(
                "the eyes cannot use {width}x{height} pictures (colour: {colour})"
            ));
        }
        self.eyes = eyes;
        Ok(())
    }

    pub fn perception_mode(&self) -> PerceptionMode {
        self.perception_mode
    }

    /// Render a real calibrated metric depth frame from any MuJoCo camera via native `mj_multiRay`
    /// (zero OpenGL context, zero ground-truth `obj_*` body pose peeking).
    pub fn render_depth_raycast(
        &self,
        cam_name: &str,
        width: i32,
        height: i32,
    ) -> Option<(Vec<f32>, DepthCameraSpec)> {
        self.raycast(cam_name, width, height, &mut [])
    }

    /// `rgba`, unless empty, receives four values per pixel: the lit surface colour and its opacity.
    pub(crate) fn raycast(
        &self,
        cam_name: &str,
        width: i32,
        height: i32,
        rgba: &mut [f32],
    ) -> Option<(Vec<f32>, DepthCameraSpec)> {
        let cname = CString::new(cam_name).ok()?;
        let mut depth = vec![0.0f32; (width.max(1) * height.max(1)) as usize];
        assert!(rgba.is_empty() || rgba.len() == 4 * depth.len());
        let (mut fx, mut fy, mut cx, mut cy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut cam_pos = [0.0f32; 3];
        let mut cam_rot = [0.0f32; 9];
        let rc = unsafe {
            fulcrum_mj_render_depth_raycast(
                self.ptr,
                cname.as_ptr(),
                width,
                height,
                depth.as_mut_ptr(),
                &mut fx,
                &mut fy,
                &mut cx,
                &mut cy,
                cam_pos.as_mut_ptr(),
                cam_rot.as_mut_ptr(),
                if rgba.is_empty() {
                    std::ptr::null_mut()
                } else {
                    rgba.as_mut_ptr()
                },
            )
        };
        if rc != 0 {
            return None;
        }
        Some((
            depth,
            DepthCameraSpec {
                width,
                height,
                stride_px: 1,
                fx,
                fy,
                cx,
                cy,
                z_sign: -1.0,
                cam_rot,
                cam_pos,
            },
        ))
    }

    pub fn list_fixed_cameras(&self) -> Vec<String> {
        let mut buf = [[0 as c_char; 32]; 16];
        let n = unsafe { fulcrum_mj_list_fixed_cameras(self.ptr, buf.as_mut_ptr(), 16) };
        (0..(n.max(0) as usize).min(16))
            .filter_map(|i| {
                unsafe { CStr::from_ptr(buf[i].as_ptr()) }
                    .to_str()
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .filter(|s| self.cameras.as_ref().is_none_or(|c| c.contains(s)))
            })
            .collect()
    }

    pub fn inspect_scene_bodies(&self) -> Vec<SceneBodyPose> {
        let mut buf = [SceneBodyPose::default(); 64];
        let n = unsafe { fulcrum_mj_list_scene_objects(self.ptr, buf.as_mut_ptr(), 64) };
        buf[..(n.max(0) as usize)].to_vec()
    }

    pub fn simulate_human_nudge(&mut self, obj_name: &str, xyz: [f64; 3]) -> Result<(), String> {
        let cname = CString::new(format!("obj_{obj_name}")).map_err(|e| e.to_string())?;
        let rc = unsafe { fulcrum_mj_nudge_body(self.ptr, cname.as_ptr(), xyz[0], xyz[1], xyz[2]) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("nudge failed for obj_{obj_name} (rc={rc})"))
        }
    }

    /// Simulate a human simultaneously sliding AND rotating a tabletop object live!
    pub fn simulate_human_nudge_pose(
        &mut self,
        obj_name: &str,
        xyz: [f64; 3],
        yaw_rad: f64,
    ) -> Result<(), String> {
        let cname = CString::new(format!("obj_{obj_name}")).map_err(|e| e.to_string())?;
        let rc = unsafe {
            fulcrum_mj_nudge_body_pose(self.ptr, cname.as_ptr(), xyz[0], xyz[1], xyz[2], yaw_rad)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("nudge_pose failed for obj_{obj_name} (rc={rc})"))
        }
    }

    pub fn joint_qpos(&self, joint_name: &str) -> f64 {
        let Ok(c) = CString::new(joint_name) else {
            return -999.0;
        };
        unsafe { fulcrum_mj_get_joint_qpos(self.ptr, c.as_ptr()) }
    }

    pub fn count_beads_in_region(&self, cx: f64, cy: f64, radius_m: f64, max_z: f64) -> i32 {
        unsafe { fulcrum_mj_count_beads_in_region(self.ptr, cx, cy, radius_m, max_z) }
    }
}

type ColourFrame<'a> = (
    &'a [f32],
    Option<&'a [u8]>,
    Option<&'a [u8]>,
    DepthCameraSpec,
);

/// Depth frames with the colour pictures that exist (fixed cameras come first).
fn with_colour<'a>(
    frames: &'a [(Vec<f32>, DepthCameraSpec)],
    colours: &'a [Vec<u8>],
) -> Vec<ColourFrame<'a>> {
    frames
        .iter()
        .enumerate()
        .map(|(i, (d, c))| (d.as_slice(), None, colours.get(i).map(Vec::as_slice), *c))
        .collect()
}

/// Depth clusters where a known object is but the eyes saw nothing, such as one that only the wrist camera shows.
fn unseen_known(
    clusters: &[ObservedCluster],
    seen: &[Seen],
    known: &[fulcrum_types::ObjectSlot],
) -> Vec<ObservedCluster> {
    let over = |c: &ObservedCluster, at: [f32; 3]| {
        (c.centroid[0] - at[0]).hypot(c.centroid[1] - at[1])
            < c.half_extents[0].max(c.half_extents[1])
    };
    let is_known = |c: &&ObservedCluster| known.iter().any(|s| over(c, s.pos_world));
    let is_seen = |c: &&ObservedCluster| {
        seen.iter()
            .any(|s| over(c, s.cluster.centroid) || over(&s.cluster, c.centroid))
    };
    clusters
        .iter()
        .filter(is_known)
        .filter(|c| !is_seen(c))
        .copied()
        .collect()
}

impl Drop for MujocoBackend {
    fn drop(&mut self) {
        unsafe {
            fulcrum_mj_destroy(self.ptr);
        }
    }
}

impl RobotBackend for MujocoBackend {
    fn receiver_quantity(&self, center: [f32; 3], half: [f32; 3]) -> Option<f64> {
        // Simulator-only measurement. Depth observations must never leak bead identities.
        if !self.has_particles || !matches!(self.perception_mode, PerceptionMode::SimOracle) {
            return None;
        }
        let radius = f64::from(half[0].min(half[1]));
        let sample = |z: f32| {
            self.count_beads_in_region(center[0].into(), center[1].into(), radius, z.into())
        };
        Some(f64::from(
            sample(center[2] + half[2]) - sample(center[2] - half[2]),
        ))
    }

    fn spec(&self) -> &RobotSpec {
        &self.spec
    }

    fn state(&self) -> ArmState {
        let mut raw = FulcrumMjState::default();
        unsafe {
            fulcrum_mj_get_state(self.ptr, &mut raw);
        }
        let dof = (raw.dof.max(1) as usize).min(MAX_DOF);
        ArmState {
            timestamp_ns: (raw.timestamp_s * 1e9) as u64,
            q: raw.q[..dof].to_vec(),
            qdot: raw.qdot[..dof].to_vec(),
            jaw_width_m: raw.jaw_width_m,
        }
    }

    fn forward_kinematics(&self, q: &[f64]) -> KinematicsFrame {
        let mut raw = FulcrumMjFk::default();
        let mut qbuf = [0.0f64; MAX_DOF];
        for (dst, &src) in qbuf.iter_mut().zip(q.iter()) {
            *dst = src;
        }
        unsafe {
            fulcrum_mj_fk(self.ptr, qbuf.as_ptr(), &mut raw);
        }
        convert_fk(&raw)
    }

    fn forward_kinematics_capsules(
        &self,
        q: &[f64],
        out: &mut CapsuleSetSoA,
    ) -> (Vector3<f64>, Matrix3<f64>) {
        let mut qbuf = [0.0f64; MAX_DOF];
        for (dst, &src) in qbuf.iter_mut().zip(q.iter()) {
            *dst = src;
        }
        let mut ee_pos = [0.0f64; 3];
        let mut ee_mat = [0.0f64; 9];
        let mut caps = [FulcrumMjWorldCapsule::default(); MAX_LINK_CAPSULES];
        let n = unsafe {
            fulcrum_mj_fk_capsules(
                self.ptr,
                qbuf.as_ptr(),
                ee_pos.as_mut_ptr(),
                ee_mat.as_mut_ptr(),
                caps.as_mut_ptr(),
            )
        };
        out.clear();
        for c in caps.iter().take((n.max(0) as usize).min(MAX_LINK_CAPSULES)) {
            out.push_tagged(
                [c.ax, c.ay, c.az],
                [c.bx, c.by, c.bz],
                c.rad,
                c.group,
                c.is_finger != 0,
            );
        }
        (
            Vector3::new(ee_pos[0], ee_pos[1], ee_pos[2]),
            Matrix3::from_row_slice(&ee_mat),
        )
    }

    fn dynamics(&self, q: &[f64], qdot: &[f64]) -> (DMatrix<f64>, DVector<f64>) {
        let dof = self.spec.dof;
        let mut qbuf = [0.0; MAX_DOF];
        let mut qdbuf = [0.0; MAX_DOF];
        for i in 0..dof.min(q.len()) {
            qbuf[i] = q[i];
            qdbuf[i] = qdot[i];
        }
        let mut m_buf = [0.0; MAX_DOF * MAX_DOF];
        let mut h_buf = [0.0; MAX_DOF];
        unsafe {
            fulcrum_mj_dynamics(
                self.ptr,
                qbuf.as_ptr(),
                qdbuf.as_ptr(),
                m_buf.as_mut_ptr(),
                h_buf.as_mut_ptr(),
            );
        }
        (
            DMatrix::from_row_slice(dof, dof, &m_buf[..(dof * dof)]),
            DVector::from_column_slice(&h_buf[..dof]),
        )
    }

    fn live_kin_and_dyn(&self) -> (ArmState, KinematicsFrame, DMatrix<f64>, DVector<f64>) {
        let dof = self.spec.dof;
        let mut raw_st = FulcrumMjState::default();
        let mut raw_fk = FulcrumMjFk::default();
        let mut m_buf = [0.0; MAX_DOF * MAX_DOF];
        let mut h_buf = [0.0; MAX_DOF];
        unsafe {
            fulcrum_mj_live_kin_and_dyn(
                self.ptr,
                &mut raw_st,
                &mut raw_fk,
                m_buf.as_mut_ptr(),
                h_buf.as_mut_ptr(),
            );
        }
        let st = ArmState {
            timestamp_ns: (raw_st.timestamp_s * 1e9) as u64,
            q: raw_st.q[..dof].to_vec(),
            qdot: raw_st.qdot[..dof].to_vec(),
            jaw_width_m: raw_st.jaw_width_m,
        };
        let fk = convert_fk(&raw_fk);
        (
            st,
            fk,
            DMatrix::from_row_slice(dof, dof, &m_buf[..(dof * dof)]),
            DVector::from_column_slice(&h_buf[..dof]),
        )
    }

    fn step_torque(&mut self, tau_nm: &[f64], gripper_width_m: f64) {
        let mut tbuf = [0.0; MAX_DOF];
        for (dst, &src) in tbuf.iter_mut().zip(tau_nm.iter()) {
            *dst = src;
        }
        if let Some(mut h) = self.helper.take() {
            h.tick(self);
            self.helper = Some(h);
        }
        unsafe {
            fulcrum_mj_step_torque(self.ptr, tbuf.as_ptr(), gripper_width_m);
        }
        self.stream_cameras();
        self.record_frame();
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

    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud_scratch: &mut PointCloudSoA) {
        self.perceive_with_mode(mem, cloud_scratch, false);
    }

    fn perceive_inspect(&self, mem: &mut WorldMemory, cloud_scratch: &mut PointCloudSoA) {
        self.perceive_with_mode(mem, cloud_scratch, true);
    }
}

impl MujocoBackend {
    /// Whether the hand is still where it last went to look with the wrist camera.
    fn at_inspected_view(&self, mem: &WorldMemory) -> bool {
        let ee = self.forward_kinematics(&self.state().q).ee_pos;
        mem.inspect_anchor.is_some_and(|a| {
            (ee - nalgebra::Vector3::from(a.map(f64::from))).norm() <= INSPECTED_VIEW_M
        })
    }

    fn perceive_with_mode(
        &self,
        mem: &mut WorldMemory,
        cloud_scratch: &mut PointCloudSoA,
        force_wrist: bool,
    ) {
        match self.perception_mode {
            PerceptionMode::DepthRaycast => {
                let now_ns = self.state().timestamp_ns;
                let Capture {
                    taken_ns,
                    frames: mut owned_frames,
                    robot: mut robot_caps,
                    mut wrist,
                    colours,
                } = self.newest_capture();
                let fixed_views = owned_frames.len();
                let shift = mem.eye_bias.shift();
                for (_, cam) in &mut owned_frames {
                    cam.cam_pos[0] -= shift[0] as f32;
                    cam.cam_pos[1] -= shift[1] as f32;
                }
                if let Some(h) = &self.helper {
                    if let Some((mut depth, mut cam)) = h.frame(self) {
                        self.sensor
                            .corrupt(&mut depth, &[], &mut cam, fixed_views + 1, now_ns);
                        owned_frames.push((depth, cam));
                    }
                    // Neither arm is an unknown object; the helper's body is added below.
                    let c = h.capsules();
                    for i in 0..c.len() {
                        robot_caps.push_tagged(
                            [c.ax[i], c.ay[i], c.az[i]],
                            [c.bx[i], c.by[i], c.bz[i]],
                            c.rad[i],
                            c.group[i],
                            c.is_finger[i] != 0,
                        );
                    }
                }
                // The wrist camera joins when it was asked for, and while the hand stays at that view.
                let inspecting = force_wrist || self.at_inspected_view(mem);
                if !inspecting {
                    mem.inspect_anchor = None;
                }
                let wrist_included = inspecting || owned_frames.is_empty();
                if wrist_included {
                    owned_frames.extend(wrist.take().or_else(|| self.sense_wrist()));
                }
                if owned_frames.is_empty() {
                    // ZERO silent fallback to ground-truth body peeking: emit empty perception
                    // so downstream tracking fails fast with `TrackingLost`.
                    cloud_scratch.clear();
                    mem.tick(cloud_scratch, &[], taken_ns, None);
                    return;
                }
                let cfg = DepthPerceptionConfig {
                    ws_min: [
                        self.spec.workspace_min_m[0] as f32 - 0.06,
                        self.spec.workspace_min_m[1] as f32 - 0.08,
                        self.spec.workspace_min_m[2] as f32 - 0.04,
                    ],
                    ws_max: [
                        self.spec.workspace_max_m[0] as f32 + 0.14,
                        self.spec.workspace_max_m[1] as f32 + 0.08,
                        self.spec.workspace_max_m[2] as f32,
                    ],
                    robot_pad_m: (mem.cfg.safety_clearance_m * 2.2).max(0.018),
                    voxel_size_m: mem.cfg.voxel_size_m.max(0.010),
                    table_margin_m: 0.008,
                    min_cluster_pts: 8,
                };
                // The learned eyes read the colours themselves; the older colour rules would only add guesses.
                let rule_colours: &[Vec<u8>] = if self.eyes.is_some() { &[] } else { &colours };
                let mut refs = with_colour(&owned_frames, rule_colours);
                let (mut table_z, mut clusters, mut signs) =
                    perceive_with_signs(&refs, &robot_caps, &cfg, cloud_scratch);

                // Active eye-in-hand fallback: if a previously-tracked object sits inside an
                // un-held active slot that was missed/occluded by the overhead fixed cameras
                // (e.g. a small lime hidden beneath the Panda palm during approach), fuse
                // calibrated `wrist_cam` depth (with < 0.125 m throat cutoff) and re-cluster.
                let needs_wrist = !wrist_included
                    && mem.objects.active_slots().iter().any(|s| {
                        s.visibility != VisibilityState::HeldByGripper as u8
                            && s.last_seen_ns < taken_ns
                            && !clusters.iter().any(|c| {
                                (c.centroid[0] - s.pos_world[0])
                                    .hypot(c.centroid[1] - s.pos_world[1])
                                    < mem.cfg.tracking_sigma_m * 3.0 + mem.cfg.voxel_size_m
                            })
                    });
                if needs_wrist {
                    if let Some(frame) = wrist.take().or_else(|| self.sense_wrist()) {
                        owned_frames.push(frame);
                        refs = with_colour(&owned_frames, rule_colours);
                        let (tz2, cl2, signs2) =
                            perceive_with_signs(&refs, &robot_caps, &cfg, cloud_scratch);
                        table_z = tz2;
                        clusters = cl2;
                        signs = signs2;
                    }
                }
                if let Some(seen) = self.look(
                    &owned_frames,
                    &colours,
                    &robot_caps,
                    table_z,
                    &cfg,
                    taken_ns,
                ) {
                    // Things lower than the table margin were cut from the cloud: put them back.
                    let low = table_z + cfg.table_margin_m;
                    for p in seen.iter().flat_map(|s| &s.points).filter(|p| p[2] < low) {
                        cloud_scratch.push(*p);
                    }
                    let known = mem.objects.active_slots();
                    let missed = unseen_known(&clusters, &seen, known);
                    clusters = seen.iter().map(|s| s.cluster).chain(missed).collect();
                    mem.seen = seen;
                }
                drop_own_shell(cloud_scratch, &robot_caps, table_z);
                let coloured: Vec<ColourView<'_>> = owned_frames
                    .iter()
                    .zip(&colours)
                    .map(|((depth, cam), rgb)| (depth.as_slice(), rgb.as_slice(), cam))
                    .collect();
                mem.note_colours(&coloured, &robot_caps, &cfg);
                clusters.extend(mem.lost_among_others(
                    &coloured,
                    &robot_caps,
                    &cfg,
                    cloud_scratch,
                    table_z,
                    &clusters,
                ));
                mem.doubts.weigh(&signs, table_z, taken_ns);
                clusters.extend(mem.doubts.believed(&signs));
                mem.doubts.stamp(cloud_scratch);
                mem.esdf.set_table_z(table_z);
                mem.note_views(&owned_frames, &robot_caps, cfg.robot_pad_m);
                if let Some(h) = &self.helper {
                    let hand = self
                        .forward_kinematics(&self.state().q)
                        .ee_pos
                        .map(|v| v as f32);
                    h.add_body([hand.x, hand.y, hand.z], cloud_scratch);
                }
                mem.tick(cloud_scratch, &clusters, taken_ns, None);
                self.update_visibility(mem, &owned_frames, &robot_caps, taken_ns);
                if let Some(h) = &self.helper {
                    h.note(
                        &self.spec,
                        mem,
                        &owned_frames[..fixed_views],
                        &robot_caps,
                        taken_ns,
                    );
                }
            }
            PerceptionMode::SimOracle => {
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
                        let lx =
                            -b.half_extents[0] + 2.0 * b.half_extents[0] * (ix as f32 / nx as f32);
                        for iy in 0..=ny {
                            let ly = -b.half_extents[1]
                                + 2.0 * b.half_extents[1] * (iy as f32 / ny as f32);
                            for iz in 0..=nz {
                                if ix > 0 && ix < nx && iy > 0 && iy < ny && iz > 0 && iz < nz {
                                    continue;
                                }
                                let lz = -b.half_extents[2]
                                    + 2.0 * b.half_extents[2] * (iz as f32 / nz as f32);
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
                        mean_rgb: None,
                    });
                }

                mem.esdf.set_table_z(self.spec.workspace_min_m[2] as f32);
                let now_ns = self.state().timestamp_ns;
                mem.tick(cloud_scratch, &clusters, now_ns, None);
            }
        }
    }
}
