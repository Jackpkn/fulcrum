//! Zero-hardcode runtime configuration and robot geometry specifications.
//!
//! Every spatial resolution, clearance margin, link collision capsule, and safety limit
//! is supplied via explicit configuration or derived dynamically from robot URDF/MJCF
//! geometry and live sensor characteristics — never baked as magic literals in solvers.

use serde::{Deserialize, Serialize};

pub const MAX_DOF: usize = 8;
pub const MAX_LINK_CAPSULES: usize = 32;

/// Link collision capsule defined in its parent link's local frame (auto-extracted from robot model).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct LinkCapsule {
    pub link_index: u32,
    /// Kinematic chain group index for non-adjacent self-collision checks (`|g_a - g_b| >= 2`).
    pub body_group: u16,
    pub is_finger: u8,
    pub _pad: u8,
    pub radius_m: f32,
    pub p0_local: [f32; 3],
    pub p1_local: [f32; 3],
    pub name: [u8; 20],
}

impl LinkCapsule {
    pub fn name_str(&self) -> &str {
        let len = self
            .name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..len]).unwrap_or("link")
    }
}

/// Robot hardware geometry and limits populated from URDF/MJCF or vendor datasheet.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RobotSpec {
    pub name: String,
    pub dof: usize,
    pub control_dt_s: f64,
    pub q_min: Vec<f64>,
    pub q_max: Vec<f64>,
    pub torque_limits_nm: Vec<f64>,
    pub max_joint_vel_rad_s: Vec<f64>,
    pub gripper_min_width_m: f64,
    pub gripper_max_width_m: f64,
    pub gripper_finger_length_m: f64,
    pub gripper_tip_overhang_m: f64,
    pub gripper_finger_half_thick_m: f64,
    pub gripper_palm_radius_m: f64,
    /// Auto-derived distance from the last wrist joint to `ee_tip` (upper wrist + palm clearance).
    pub wrist_length_m: f64,
    /// Auto-derived lateral half-width of the gripper palm housing.
    pub palm_half_width_m: f64,
    pub link_capsules: Vec<LinkCapsule>,
    /// Configuration-invariant bound on the distance from joint `i`'s axis to any collision point
    /// it moves (derived from the kinematic model). Any robot point's speed is bounded by
    /// `sum_i |qdot_i| * joint_sweep_radius_m[i]`, which makes continuous collision checks sound.
    pub joint_sweep_radius_m: Vec<f64>,
    /// Same bound restricted to the end-effector site (used to bound held-payload motion).
    pub joint_ee_radius_m: Vec<f64>,
    pub workspace_min_m: [f64; 3],
    pub workspace_max_m: [f64; 3],
}

impl RobotSpec {
    /// Validate invariants up front — fail fast rather than running with malformed limits.
    pub fn validate(&self) -> Result<(), String> {
        if self.dof == 0 || self.dof > MAX_DOF {
            return Err(format!("invalid dof={} (must be 1..={MAX_DOF})", self.dof));
        }
        if self.control_dt_s <= 0.0 || !self.control_dt_s.is_finite() {
            return Err(format!("invalid control_dt_s={}", self.control_dt_s));
        }
        if self.q_min.len() != self.dof
            || self.q_max.len() != self.dof
            || self.torque_limits_nm.len() != self.dof
            || self.max_joint_vel_rad_s.len() != self.dof
        {
            return Err("joint limit vectors must match dof".to_string());
        }
        for i in 0..self.dof {
            if self.q_min[i] >= self.q_max[i] {
                return Err(format!("joint {i}: q_min >= q_max"));
            }
            if self.torque_limits_nm[i] <= 0.0 || self.max_joint_vel_rad_s[i] <= 0.0 {
                return Err(format!("joint {i}: non-positive torque/velocity limit"));
            }
        }
        if self.joint_sweep_radius_m.len() != self.dof || self.joint_ee_radius_m.len() != self.dof {
            return Err("joint sweep radius vectors must match dof".to_string());
        }
        if self
            .joint_sweep_radius_m
            .iter()
            .chain(self.joint_ee_radius_m.iter())
            .any(|r| !r.is_finite() || *r < 0.0)
            || self.joint_sweep_radius_m.iter().all(|r| *r <= 0.0)
        {
            return Err(
                "joint sweep radii must be finite, non-negative, and not all zero".to_string(),
            );
        }
        if self.link_capsules.is_empty() {
            return Err(
                "link_capsules cannot be empty (collision safety requires robot geometry)"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// Spatial ESDF and collision clearance parameters derived from sensor resolution + robot accuracy.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SpatialConfig {
    /// ESDF voxel edge length (m) — derived from depth pixel spacing, never hardcoded in solver.
    pub voxel_size_m: f32,
    /// Number of voxel cells around occupied points over which signed distance is maintained.
    pub esdf_truncation_cells: i32,
    /// 1-sigma depth/tracking measurement noise (m).
    pub tracking_sigma_m: f32,
    /// Minimum swept-volume surface clearance required to approve motion (m).
    pub safety_clearance_m: f32,
    /// Step resolution used when sweeping capsules along trajectory segments (m).
    pub ccd_sweep_step_m: f32,
    /// Distance threshold for matching live RGB-D clusters to tracked `ObjectSlot`s (m).
    pub tracker_assoc_radius_m: f32,
    /// Local search radius when re-acquiring a human-moved object without waking the VLM (m).
    pub disturbance_reacquire_radius_m: f32,
    /// Maximum age (ns) before a lost object triggers a hard `TrackingLost` fault.
    pub tracking_max_age_ns: u64,
}

impl SpatialConfig {
    /// Derive spatial parameters directly from sensor depth spacing, tracking noise sigma, and
    /// controller tracking error instead of picking ad-hoc magic numbers.
    pub fn derive_from_sensor(
        depth_pixel_spacing_m: f32,
        tracking_sigma_m: f32,
        controller_pos_tol_m: f32,
        min_object_feature_m: f32,
        tracking_max_age_ns: u64,
    ) -> Result<Self, String> {
        if depth_pixel_spacing_m <= 0.0
            || tracking_sigma_m <= 0.0
            || controller_pos_tol_m <= 0.0
            || min_object_feature_m <= 0.0
        {
            return Err(
                "all sensor/geometry derivation inputs must be strictly positive".to_string(),
            );
        }
        // Nyquist-aligned voxel pitch: coarse enough to bridge depth spacing, fine enough for min feature.
        let voxel_size_m = (2.0 * depth_pixel_spacing_m)
            .clamp(0.25 * min_object_feature_m, 0.5 * min_object_feature_m);
        // 3-sigma tracking uncertainty + controller error = mathematically grounded clearance margin.
        let safety_clearance_m = 3.0 * tracking_sigma_m + controller_pos_tol_m;
        let ccd_sweep_step_m = 0.5 * voxel_size_m;
        Ok(Self {
            voxel_size_m,
            esdf_truncation_cells: 6,
            tracking_sigma_m,
            safety_clearance_m,
            ccd_sweep_step_m,
            tracker_assoc_radius_m: 3.0 * min_object_feature_m,
            disturbance_reacquire_radius_m: 12.0 * min_object_feature_m,
            tracking_max_age_ns,
        })
    }
}

/// Physical force, slip, and stacking stability limits (zero fallback when breached).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SafetyConfig {
    pub default_force_limit_n: f64,
    pub touchdown_force_n: f64,
    pub slip_jaw_collapse_m: f64,
    pub slip_payload_drop_ratio: f64,
    pub observer_gain_hz: f64,
    /// Minimum fraction of base support radius kept as CoM margin when stacking.
    pub stack_com_margin_ratio: f64,
    /// Maximum allowed base surface tilt angle (rad) to allow stacking.
    pub stack_max_surface_tilt_rad: f64,
    /// Maximum gentle table contact force (N) permitted during 2-step table-pivot flip.
    pub flip_pivot_contact_force_n: f64,
}

/// Motion planner and Geometric Fabric gains (configured per robot class).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MotionConfig {
    pub fabric_kp_pos: f64,
    pub fabric_kd_pos: f64,
    pub fabric_kp_rot: f64,
    pub fabric_kd_rot: f64,
    pub fabric_nullspace_gain: f64,
    pub fabric_repulsion_gain: f64,
    pub fabric_max_speed_m_s: f64,
    pub rrt_max_iters: usize,
    pub rrt_step_rad: f64,
    pub rrt_shortcut_iters: usize,
    /// Random IK restarts explored beyond the current and mid-range seeds.
    pub ik_restarts: usize,
    /// End-effector orientation tolerance accepted by IK (rad).
    pub ik_rot_tol_rad: f64,
}

/// Complete validated kernel configuration loaded at startup.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KernelConfig {
    pub robot: RobotSpec,
    pub spatial: SpatialConfig,
    pub safety: SafetyConfig,
    pub motion: MotionConfig,
}

impl KernelConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.robot.validate()?;
        if self.spatial.voxel_size_m <= 0.0 || self.spatial.safety_clearance_m <= 0.0 {
            return Err("spatial voxel_size_m and safety_clearance_m must be > 0".to_string());
        }
        if self.safety.default_force_limit_n <= 0.0
            || self.safety.touchdown_force_n <= 0.0
            || self.safety.stack_com_margin_ratio <= 0.0
            || self.safety.stack_com_margin_ratio >= 1.0
        {
            return Err("invalid SafetyConfig thresholds".to_string());
        }
        Ok(())
    }
}
