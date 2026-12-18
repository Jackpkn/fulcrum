use crate::error::{Real2SimError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Inclusive physical parameter range `[min, max]` for domain randomization sweeps.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Interval {
    pub min: f64,
    pub max: f64,
}

impl Interval {
    pub fn fixed(v: f64) -> Self {
        Self { min: v, max: v }
    }

    pub fn validate(&self, field: &str, positive_only: bool) -> Result<()> {
        if !self.min.is_finite() || !self.max.is_finite() {
            return Err(Real2SimError::Validation(format!(
                "{field} bounds must be finite"
            )));
        }
        if self.min > self.max {
            return Err(Real2SimError::Validation(format!(
                "{field} min ({}) > max ({})",
                self.min, self.max
            )));
        }
        if positive_only && self.min <= 0.0 {
            return Err(Real2SimError::Validation(format!(
                "{field} min ({}) must be > 0",
                self.min
            )));
        }
        Ok(())
    }
}

/// Supported rigid or composite collision/visual shapes derived from segmentation, retrieval, or mesh fit.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeomShape {
    Box {
        half_extents: [f64; 3],
    },
    HollowBox {
        half_extents: [f64; 3],
        wall_thickness: f64,
    },
    Cylinder {
        radius: f64,
        half_height: f64,
    },
    HollowCylinder {
        radius: f64,
        half_height: f64,
        wall_thickness: f64,
        #[serde(default = "default_hollow_segments")]
        segments: u32,
    },
    Bottle {
        body_radius: f64,
        body_half_height: f64,
        neck_radius: f64,
        neck_half_height: f64,
    },
    Sphere {
        radius: f64,
    },
    Capsule {
        radius: f64,
        half_height: f64,
    },
    Mesh {
        asset_path: String,
        scale: [f64; 3],
    },
}

fn default_hollow_segments() -> u32 {
    12
}

impl GeomShape {
    pub fn validate(&self, owner: &str) -> Result<()> {
        match self {
            Self::Box { half_extents } => {
                validate_positive_vec(half_extents, &format!("{owner}.half_extents"))
            }
            Self::HollowBox {
                half_extents,
                wall_thickness,
            } => {
                validate_positive_vec(half_extents, &format!("{owner}.half_extents"))?;
                validate_positive(*wall_thickness, &format!("{owner}.wall_thickness"))?;
                let min_half = half_extents[0].min(half_extents[1]).min(half_extents[2]);
                if *wall_thickness >= min_half {
                    return Err(Real2SimError::Validation(format!(
                        "{owner}.wall_thickness ({wall_thickness}) must be < min half_extents ({min_half})"
                    )));
                }
                Ok(())
            }
            Self::Cylinder {
                radius,
                half_height,
            }
            | Self::Capsule {
                radius,
                half_height,
            } => {
                validate_positive(*radius, &format!("{owner}.radius"))?;
                validate_positive(*half_height, &format!("{owner}.half_height"))
            }
            Self::HollowCylinder {
                radius,
                half_height,
                wall_thickness,
                segments,
            } => {
                validate_positive(*radius, &format!("{owner}.radius"))?;
                validate_positive(*half_height, &format!("{owner}.half_height"))?;
                validate_positive(*wall_thickness, &format!("{owner}.wall_thickness"))?;
                let limit = radius.min(*half_height);
                if *wall_thickness >= limit {
                    return Err(Real2SimError::Validation(format!(
                        "{owner}.wall_thickness ({wall_thickness}) must be < min(radius, half_height) ({limit})"
                    )));
                }
                if !(6..=36).contains(segments) {
                    return Err(Real2SimError::Validation(format!(
                        "{owner}.segments ({segments}) must be in [6, 36]"
                    )));
                }
                Ok(())
            }
            Self::Bottle {
                body_radius,
                body_half_height,
                neck_radius,
                neck_half_height,
            } => {
                validate_positive(*body_radius, &format!("{owner}.body_radius"))?;
                validate_positive(*body_half_height, &format!("{owner}.body_half_height"))?;
                validate_positive(*neck_radius, &format!("{owner}.neck_radius"))?;
                validate_positive(*neck_half_height, &format!("{owner}.neck_half_height"))?;
                if *neck_radius > *body_radius {
                    return Err(Real2SimError::Validation(format!(
                        "{owner}.neck_radius ({neck_radius}) must be <= body_radius ({body_radius})"
                    )));
                }
                Ok(())
            }
            Self::Sphere { radius } => validate_positive(*radius, &format!("{owner}.radius")),
            Self::Mesh { asset_path, scale } => {
                if asset_path.trim().is_empty() {
                    return Err(Real2SimError::Validation(format!(
                        "{owner}.asset_path cannot be empty"
                    )));
                }
                validate_positive_vec(scale, &format!("{owner}.scale"))
            }
        }
    }
}

/// Surface optical & fragility classification for glass, transparent plastic, ceramic, metal, etc.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MaterialKind {
    Opaque,
    Glass,
    ClearPlastic,
    Ceramic,
    Metal,
    Wood,
}

/// Explicit material rendering and fragility properties for RL and visual fidelity.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OpticalMaterial {
    pub kind: MaterialKind,
    #[serde(default = "default_specular")]
    pub specular: f64,
    #[serde(default = "default_shininess")]
    pub shininess: f64,
    #[serde(default)]
    pub max_safe_force_n: Option<f64>,
}

fn default_specular() -> f64 {
    0.5
}

fn default_shininess() -> f64 {
    0.5
}

impl OpticalMaterial {
    pub fn validate(&self, owner: &str) -> Result<()> {
        validate_unit(self.specular, &format!("{owner}.specular"))?;
        validate_unit(self.shininess, &format!("{owner}.shininess"))?;
        if let Some(f) = self.max_safe_force_n {
            validate_positive(f, &format!("{owner}.max_safe_force_n"))?;
        }
        Ok(())
    }
}

/// Physical uncertainty priors for a single object (derived from retrieval or sensor estimates).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PhysicsBand {
    pub mass_kg: Interval,
    pub friction: Interval,
    #[serde(default = "default_xy_jitter")]
    pub pose_jitter_xy_m: f64,
    #[serde(default)]
    pub yaw_jitter_rad: f64,
}

fn default_xy_jitter() -> f64 {
    0.0
}

impl PhysicsBand {
    pub fn validate(&self, owner: &str) -> Result<()> {
        self.mass_kg.validate(&format!("{owner}.mass_kg"), true)?;
        self.friction.validate(&format!("{owner}.friction"), true)?;
        if !self.pose_jitter_xy_m.is_finite() || self.pose_jitter_xy_m < 0.0 {
            return Err(Real2SimError::Validation(format!(
                "{owner}.pose_jitter_xy_m must be finite and >= 0"
            )));
        }
        if !self.yaw_jitter_rad.is_finite() || self.yaw_jitter_rad < 0.0 {
            return Err(Real2SimError::Validation(format!(
                "{owner}.yaw_jitter_rad must be finite and >= 0"
            )));
        }
        Ok(())
    }
}

/// Articulation joint specification (e.g., cabinet door hinge or sliding drawer rail).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Hinge,
    Slide,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArticulationSpec {
    pub joint_name: String,
    pub kind: JointKind,
    pub axis: [f64; 3],
    pub anchor_local: [f64; 3],
    pub range: Interval,
    pub damping: Interval,
    #[serde(default)]
    pub motorized: bool,
    #[serde(default = "default_ctrl_force")]
    pub max_effort: f64,
    pub child_shape: GeomShape,
    pub child_offset_local: [f64; 3],
    pub child_mass_kg: f64,
    #[serde(default = "default_child_rgba")]
    pub child_rgba: [f64; 4],
}

fn default_ctrl_force() -> f64 {
    20.0
}

fn default_child_rgba() -> [f64; 4] {
    [0.62, 0.52, 0.40, 1.0]
}

impl ArticulationSpec {
    pub fn validate(&self, owner: &str) -> Result<()> {
        validate_identifier(&self.joint_name, &format!("{owner}.joint_name"))?;
        validate_finite_vec(&self.axis, &format!("{owner}.axis"))?;
        if self.axis.iter().map(|v| v * v).sum::<f64>() <= 1e-12 {
            return Err(Real2SimError::Validation(format!(
                "{owner}.axis cannot be zero"
            )));
        }
        validate_finite_vec(&self.anchor_local, &format!("{owner}.anchor_local"))?;
        self.range.validate(&format!("{owner}.range"), false)?;
        self.damping.validate(&format!("{owner}.damping"), false)?;
        if self.damping.min < 0.0 {
            return Err(Real2SimError::Validation(format!(
                "{owner}.damping.min must be >= 0"
            )));
        }
        validate_positive(self.max_effort, &format!("{owner}.max_effort"))?;
        self.child_shape.validate(&format!("{owner}.child_shape"))?;
        validate_finite_vec(
            &self.child_offset_local,
            &format!("{owner}.child_offset_local"),
        )?;
        validate_positive(self.child_mass_kg, &format!("{owner}.child_mass_kg"))?;
        validate_rgba(&self.child_rgba, &format!("{owner}.child_rgba"))
    }
}

/// A rigid or articulated object reconstructed from visual observation + asset retrieval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ObjectSpec {
    pub id: String,
    pub category: String,
    pub pos_xyz: [f64; 3],
    #[serde(default = "default_quat")]
    pub quat_wxyz: [f64; 4],
    pub shape: GeomShape,
    pub physics: PhysicsBand,
    #[serde(default)]
    pub movable: bool,
    #[serde(default = "default_obj_rgba")]
    pub rgba: [f64; 4],
    #[serde(default)]
    pub material: Option<OpticalMaterial>,
    #[serde(default)]
    pub inside_of: Option<String>,
    #[serde(default)]
    pub articulation: Option<ArticulationSpec>,
    #[serde(default)]
    pub source_note: Option<String>,
}

fn default_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

fn default_obj_rgba() -> [f64; 4] {
    [0.75, 0.30, 0.25, 1.0]
}

impl ObjectSpec {
    pub fn validate(&self) -> Result<()> {
        validate_identifier(&self.id, "object.id")?;
        if self.category.trim().is_empty() {
            return Err(Real2SimError::Validation(format!(
                "object `{}`.category cannot be empty",
                self.id
            )));
        }
        validate_finite_vec(&self.pos_xyz, &format!("{}.pos_xyz", self.id))?;
        validate_quat(&self.quat_wxyz, &format!("{}.quat_wxyz", self.id))?;
        self.shape.validate(&self.id)?;
        self.physics.validate(&self.id)?;
        validate_rgba(&self.rgba, &format!("{}.rgba", self.id))?;
        if let Some(mat) = &self.material {
            mat.validate(&format!("{}.material", self.id))?;
        }
        if let Some(art) = &self.articulation {
            art.validate(&format!("{}.articulation", self.id))?;
        }
        Ok(())
    }
}

/// Primary support surface (table, counter, workbench).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SupportSpec {
    pub name: String,
    pub center_xyz: [f64; 3],
    pub half_extents: [f64; 3],
    pub friction: Interval,
    #[serde(default = "default_support_rgba")]
    pub rgba: [f64; 4],
}

fn default_support_rgba() -> [f64; 4] {
    [0.78, 0.72, 0.62, 1.0]
}

impl SupportSpec {
    pub fn validate(&self) -> Result<()> {
        validate_identifier(&self.name, "support.name")?;
        validate_finite_vec(&self.center_xyz, "support.center_xyz")?;
        validate_positive_vec(&self.half_extents, "support.half_extents")?;
        self.friction.validate("support.friction", true)?;
        validate_rgba(&self.rgba, "support.rgba")
    }
}

/// Calibrated scene camera mounted inside the generated simulation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CameraSpec {
    pub name: String,
    pub pos_xyz: [f64; 3],
    pub xyaxes: [f64; 6],
    pub fovy_deg: f64,
}

impl CameraSpec {
    pub fn validate(&self) -> Result<()> {
        validate_identifier(&self.name, "camera.name")?;
        validate_finite_vec(&self.pos_xyz, &format!("{}.pos_xyz", self.name))?;
        for &v in &self.xyaxes {
            if !v.is_finite() {
                return Err(Real2SimError::Validation(format!(
                    "{}.xyaxes must be finite",
                    self.name
                )));
            }
        }
        validate_positive(self.fovy_deg, &format!("{}.fovy_deg", self.name))
    }
}

/// Optional simple 3-axis Cartesian gripper probe for RL interaction inside generated scenes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GripperProbeSpec {
    pub start_xyz: [f64; 3],
    pub workspace_min: [f64; 3],
    pub workspace_max: [f64; 3],
    pub max_force_n: f64,
}

impl GripperProbeSpec {
    pub fn validate(&self) -> Result<()> {
        validate_finite_vec(&self.start_xyz, "probe.start_xyz")?;
        validate_finite_vec(&self.workspace_min, "probe.workspace_min")?;
        validate_finite_vec(&self.workspace_max, "probe.workspace_max")?;
        for i in 0..3 {
            if self.workspace_min[i] >= self.workspace_max[i] {
                return Err(Real2SimError::Validation(format!(
                    "probe.workspace_min[{i}] must be < workspace_max[{i}]"
                )));
            }
        }
        validate_positive(self.max_force_n, "probe.max_force_n")
    }
}

/// Complete Real2Sim physics scene blueprint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SceneSpec {
    pub scene_name: String,
    pub timestep_s: f64,
    pub gravity_z: f64,
    pub support: SupportSpec,
    pub objects: Vec<ObjectSpec>,
    #[serde(default)]
    pub cameras: Vec<CameraSpec>,
    #[serde(default)]
    pub gripper_probe: Option<GripperProbeSpec>,
}

impl SceneSpec {
    pub fn validate(&self) -> Result<()> {
        validate_identifier(&self.scene_name, "scene_name")?;
        validate_positive(self.timestep_s, "timestep_s")?;
        if !self.gravity_z.is_finite() {
            return Err(Real2SimError::Validation("gravity_z must be finite".into()));
        }
        self.support.validate()?;

        let mut seen_ids = HashSet::new();
        let mut seen_joints = HashSet::new();
        seen_ids.insert(self.support.name.clone());

        for obj in &self.objects {
            obj.validate()?;
            if !seen_ids.insert(obj.id.clone()) {
                return Err(Real2SimError::Validation(format!(
                    "duplicate body/object id: `{}`",
                    obj.id
                )));
            }
            if let Some(art) = &obj.articulation {
                if !seen_joints.insert(art.joint_name.clone()) {
                    return Err(Real2SimError::Validation(format!(
                        "duplicate joint name: `{}`",
                        art.joint_name
                    )));
                }
            }
        }

        for obj in &self.objects {
            if let Some(parent_id) = &obj.inside_of {
                if parent_id == &obj.id {
                    return Err(Real2SimError::Validation(format!(
                        "object `{}` cannot have inside_of pointing to itself",
                        obj.id
                    )));
                }
                if !self.objects.iter().any(|cand| &cand.id == parent_id) {
                    return Err(Real2SimError::Validation(format!(
                        "object `{}` references unknown inside_of container `{parent_id}`",
                        obj.id
                    )));
                }
            }
        }

        let mut seen_cams = HashSet::new();
        for cam in &self.cameras {
            cam.validate()?;
            if !seen_cams.insert(cam.name.clone()) {
                return Err(Real2SimError::Validation(format!(
                    "duplicate camera name: `{}`",
                    cam.name
                )));
            }
        }

        if let Some(probe) = &self.gripper_probe {
            probe.validate()?;
        }
        Ok(())
    }
}

fn validate_identifier(s: &str, field: &str) -> Result<()> {
    let trimmed = s.trim();
    if trimmed.is_empty()
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(Real2SimError::Validation(format!(
            "{field} `{s}` must be non-empty ASCII [a-zA-Z0-9_-]"
        )));
    }
    Ok(())
}

fn validate_positive(v: f64, field: &str) -> Result<()> {
    if !v.is_finite() || v <= 0.0 {
        return Err(Real2SimError::Validation(format!(
            "{field} ({v}) must be finite and > 0"
        )));
    }
    Ok(())
}

fn validate_positive_vec(v: &[f64; 3], field: &str) -> Result<()> {
    for (i, &val) in v.iter().enumerate() {
        validate_positive(val, &format!("{field}[{i}]"))?;
    }
    Ok(())
}

fn validate_finite_vec(v: &[f64; 3], field: &str) -> Result<()> {
    for (i, &val) in v.iter().enumerate() {
        if !val.is_finite() {
            return Err(Real2SimError::Validation(format!(
                "{field}[{i}] must be finite"
            )));
        }
    }
    Ok(())
}

fn validate_quat(q: &[f64; 4], field: &str) -> Result<()> {
    for (i, &v) in q.iter().enumerate() {
        if !v.is_finite() {
            return Err(Real2SimError::Validation(format!(
                "{field}[{i}] must be finite"
            )));
        }
    }
    let norm = q.iter().map(|x| x * x).sum::<f64>();
    if norm <= 1e-12 {
        return Err(Real2SimError::Validation(format!("{field} cannot be zero")));
    }
    Ok(())
}

fn validate_rgba(c: &[f64; 4], field: &str) -> Result<()> {
    for (i, &v) in c.iter().enumerate() {
        validate_unit(v, &format!("{field}[{i}]"))?;
    }
    Ok(())
}

fn validate_unit(v: f64, field: &str) -> Result<()> {
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(Real2SimError::Validation(format!(
            "{field} ({v}) must be within [0, 1]"
        )));
    }
    Ok(())
}
