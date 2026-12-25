//! Flat `#[repr(C)]` memory structures shared across System 1, System 2, and Agent SDK.
//! Zero heap allocations on the hot path.

use crate::config::MAX_DOF;
use crate::fault::SafetyFault;
use crate::hash::ObjectKey;
use serde::{Deserialize, Serialize};

pub const MAX_OBJECT_SLOTS: usize = 128;
pub const MAX_SKILL_ENTRIES: usize = 64;
pub const DELTA_RING_CAPACITY: usize = 256;
pub const MAX_CLUSTERS: usize = 64;

/// Unlabeled 3D foreground cluster discovered directly from live RGB-D / depth sensors.
/// Starts with `tagged_key = ObjectKey::EMPTY` until a VLM visually identifies and tags it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct UnlabeledCluster {
    pub cluster_id: u32,
    pub point_count: u32,
    pub centroid: [f32; 3],
    pub half_extents: [f32; 3],
    pub quat_world: [f32; 4],
    pub tagged_key: ObjectKey,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisibilityState {
    #[default]
    Empty = 0,
    Visible = 1,
    Occluded = 2,
    MovedUnconfirmed = 3,
    HeldByGripper = 4,
    TrackingLost = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GraspMode {
    #[default]
    TopPinch = 0,
    SidePinch = 1,
    RimGrasp = 2,
    HandlePull = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialClass {
    #[default]
    Unknown = 0,
    RigidPlastic = 1,
    Wood = 2,
    Metal = 3,
    Ceramic = 4,
    Glass = 5,
    SoftDeformable = 6,
}

/// Single working-memory entity slot updated at 60–200 Hz by System 2.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ObjectSlot {
    pub key: ObjectKey,
    /// World-frame center position [x, y, z] (m).
    pub pos_world: [f32; 3],
    /// World-frame orientation quaternion [w, x, y, z].
    pub quat_world: [f32; 4],
    /// Linear velocity [vx, vy, vz] (m/s).
    pub vel_world: [f32; 3],
    /// Oriented bounding box half-extents [hx, hy, hz] (m).
    pub half_extents: [f32; 3],
    /// Surface normal of top face in world frame (for stacking stability).
    pub top_normal_world: [f32; 3],
    /// Semantic physical priors (set once by VLM / agent).
    pub fragility: f32,
    pub tilt_limit_rad: f32,
    pub mass_prior_kg: f32,
    pub confidence: f32,
    pub last_seen_ns: u64,
    pub occluded_by_slot: i32,
    pub visibility: u8,
    pub material: u8,
    pub is_container: u8,
    pub has_liquid: u8,
    /// UTF-8 short human label (truncated to 32 bytes, null-padded) for agent inspection.
    pub label: [u8; 32],
    /// Monotonic persistent System 2 track ID (survives synonym drift and workspace jumps).
    pub track_id: u32,
    pub _pad_sig: u32,
    /// Rotation-invariant 8-float physical signature for sub-2us re-identification:
    /// [major_xy, minor_xy, hz, 0.02*ln(vol), 0.05*aspect_xy, 0.05*aspect_zx, 0.1*top_z, height].
    pub visual_sig: [f32; 8],
}

impl ObjectSlot {
    pub fn set_label(&mut self, text: &str) {
        self.label = [0u8; 32];
        let bytes = text.as_bytes();
        let n = bytes.len().min(31);
        self.label[..n].copy_from_slice(&bytes[..n]);
    }

    pub fn label_str(&self) -> &str {
        let len = self
            .label
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.label.len());
        std::str::from_utf8(&self.label[..len]).unwrap_or("")
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.key.is_empty() && self.visibility != VisibilityState::Empty as u8
    }
}

/// Object-centric skill prior keyed by `class_hash` (strictly object-local coordinates).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SkillEntry {
    pub class_hash: u64,
    pub preferred_grasp: u8,
    pub _pad: [u8; 3],
    pub learned_grip_force_n: f32,
    pub local_grasp_offset: [f32; 3],
    pub local_grasp_quat: [f32; 4],
    pub local_flip_axis: [f32; 3],
    pub approach_clearance_m: f32,
    pub successes: u32,
    pub slips: u32,
    pub jams: u32,
    pub last_fault_kind: u32,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeltaEventKind {
    #[default]
    None = 0,
    ObjectTagged = 1,
    MovedByDisturbance = 2,
    GraspSucceeded = 3,
    PlaceSucceeded = 4,
    StackSucceeded = 5,
    FlipSucceeded = 6,
    BlockerCleared = 7,
    SafetyFaultRaised = 8,
    PushSucceeded = 9,
    PourSucceeded = 10,
    PullSucceeded = 11,
    CarrySucceeded = 12,
    PressSucceeded = 13,
    InsertSucceeded = 14,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DeltaEvent {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub kind: u32,
    pub fault_kind: u32,
    pub subject: ObjectKey,
    pub secondary: ObjectKey,
    pub pos_world: [f32; 3],
    pub metric: f32,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControllerMode {
    #[default]
    Idle = 0,
    Executing = 1,
    SafeHold = 2,
    Faulted = 3,
}

/// Live 1 kHz robot telemetry published into the zero-copy Blackboard.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct RobotTelemetry {
    pub timestamp_ns: u64,
    pub mode: u32,
    pub dof: u32,
    pub q: [f32; MAX_DOF],
    pub qdot: [f32; MAX_DOF],
    pub ee_pos: [f32; 3],
    pub ee_quat: [f32; 4],
    pub jaw_width_m: f32,
    pub ext_force_world: [f32; 3],
    pub estimated_payload_n: f32,
    pub held_object: ObjectKey,
    pub active_fault: SafetyFault,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommandOp {
    #[default]
    Noop = 0,
    TagObject = 1,
    Pick = 2,
    PlaceAtPose = 3,
    Stack = 4,
    Flip = 5,
    ClearBlocker = 6,
    ReleaseHold = 7,
    EmergencyStop = 8,
    Push = 9,
    Pour = 10,
    PullArticulated = 11,
    Carry = 12,
    Press = 13,
    Insert = 14,
    InspectView = 15,
}

/// Zero-copy command packet written by any Agent/MCP client into shared memory.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct CommandPacket {
    pub cmd_id: u64,
    pub op: u32,
    pub grasp_mode: u32,
    pub primary: ObjectKey,
    pub secondary: ObjectKey,
    pub target_pos: [f32; 3],
    pub target_axis: [f32; 3],
    pub angle_rad: f32,
    pub allow_auto_clear_blocker: u8,
    pub upright_lock: u8,
    pub fragility: u8,
    pub is_container: u8,
    pub label: [u8; 32],
}

/// Zero-copy command completion receipt written back by System 1.
#[repr(C)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CommandReceipt {
    pub cmd_id: u64,
    pub ok: u8,
    pub auto_cleared_blocker: u8,
    pub _pad: [u8; 2],
    pub duration_us: u64,
    pub peak_force_n: f32,
    pub min_clearance_m: f32,
    pub fault: SafetyFault,
}

impl Default for CommandReceipt {
    fn default() -> Self {
        Self {
            cmd_id: 0,
            ok: 0,
            auto_cleared_blocker: 0,
            _pad: [0; 2],
            duration_us: 0,
            peak_force_n: 0.0,
            min_clearance_m: 0.0,
            fault: SafetyFault::NONE,
        }
    }
}
