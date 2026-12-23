//! Platform-neutral skill programs.
//!
//! A skill program owns a skill's decisions (grasp mode, poses, heights, checks, retries, faults) and
//! asks the platform for one primitive at a time. Each platform runs primitives with its own
//! controller (LIBERO: robosuite OSC at 20 Hz; daemon / real arm: 1 kHz torque) and reports the
//! outcome plus a fresh arm reading. Programs never touch a controller, so one program serves every
//! platform.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Arm reading attached to every outcome.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct ArmReading {
    pub ee_pos: [f64; 3],
    pub ee_yaw: f64,
    pub jaw_width_m: f64,
    /// The held object slipped during the last slip-checked motion (sticky until `ClearSlip`).
    #[serde(default)]
    pub slip: bool,
    /// Grip-site position in the world, when the platform reports it.
    #[serde(default)]
    pub grip_site_m: Option<[f64; 3]>,
}

/// Held-object facts the platform must apply before later primitives (e.g. payload mass slows lifts).
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct HeldUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rim_offset_xy: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rolling: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload_mass_kg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub half_extents: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bottom_below_ee_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_jaw_width_m: Option<f64>,
    /// Oblique plate-scoop hold: `[yaw, tilt_deg, tilt_dir, outward_x, outward_y]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plate_scoop: Option<[f64; 5]>,
}

/// Optional motion tuning (platform defaults when `None`).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq)]
pub struct MotionLimits {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tol_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_steps_before_stall: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_step_speed: Option<f64>,
    /// Abort the motion if the held object slips in the grasp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub check_slip: Option<bool>,
}

impl MotionLimits {
    pub fn steps(max_steps: u32) -> Self {
        Self {
            max_steps: Some(max_steps),
            ..Default::default()
        }
    }

    pub fn full(
        max_steps: Option<u32>,
        tol_m: f64,
        min_steps_before_stall: u32,
        max_step_speed: Option<f64>,
    ) -> Self {
        Self {
            max_steps,
            tol_m: Some(tol_m),
            min_steps_before_stall: Some(min_steps_before_stall),
            max_step_speed,
            check_slip: None,
        }
    }
}

/// Wrist orientation request: yaw (None = keep current) and optional tilt.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq)]
pub struct WristPose {
    pub yaw_rad: Option<f64>,
    pub tilt_deg: Option<f64>,
    pub tilt_dir_rad: f64,
}

/// One request to the platform.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Primitive {
    /// Clear the platform's held-object state (start of a grasp).
    ClearHeld,
    SetHeld(HeldUpdate),
    /// Audit/telemetry phase label for the following motions.
    Phase {
        name: String,
    },
    SetAperture {
        width_m: f64,
    },
    Grip {
        closed: bool,
        settle_steps: u32,
    },
    /// Find a collision-checked transit to hover above `xy`.
    PlanTransit {
        xy: [f64; 2],
        hover_z: f64,
        exclude: Vec<String>,
    },
    MoveWaypoints {
        waypoints: Vec<[f64; 3]>,
        wrist: WristPose,
        exclude: Vec<String>,
    },
    MoveTo {
        xyz: [f64; 3],
        wrist: WristPose,
        allow_contact_stall: bool,
        limits: MotionLimits,
    },
    /// Wrist-camera centring correction around the expected grasp point.
    WristServo {
        expected_xyz: [f64; 3],
        use_rim: bool,
    },
    /// Refresh the main depth image used by clearance checks.
    CaptureScene,
    /// Audit phase "idle" with no active target.
    Idle,
    /// Re-observe the scene (refresh tracked objects).
    ObserveWorld,
    /// Force-record the current camera frame.
    RecordFrame,
    /// Fresh depth: signed offset along `dir` (relative to `anchor`) of the first surface met when
    /// marching from `anchor - dir * lead_in_m` up to `reach_m` past the anchor.
    FaceOffset {
        anchor: [f64; 3],
        dir: [f64; 3],
        lead_in_m: f64,
        reach_m: f64,
    },
    /// Fresh depth: points ahead of `origin` along `dir` (0 < t <= `max_t_m`), within `half_width_m`
    /// laterally and at least `min_dz_m` above `origin`; returns their count and 2nd-percentile `t`.
    OverheadPoints {
        origin: [f64; 3],
        dir: [f64; 3],
        max_t_m: f64,
        half_width_m: f64,
        min_dz_m: f64,
    },
    /// Reset the held-object slip flag.
    ClearSlip,
    /// Audit phase with an explicit active target; `supports` adds the platform's active supports.
    Audit {
        phase: String,
        target: Option<String>,
        supports: bool,
    },
    /// Model the held payload (centred at `center`, rim-pinched when `rim_offset_xy` is set) as EE-local
    /// collision geometry for the following carry checks and motions.
    AttachPayload {
        center: [f64; 3],
        rim_offset_xy: Option<[f64; 2]>,
    },
    /// Collision-check a carry path from the current wrist orientation to `end`. Route checks sweep the
    /// attached payload; `descent` checks interpolate per waypoint and only mask the payload from depth.
    CheckCarry {
        route_id: Option<usize>,
        waypoints: Vec<[f64; 3]>,
        end: WristPose,
        descent: bool,
        exclude: Vec<String>,
        n_samples: u32,
        min_clearance_m: f64,
    },
    /// Blended carry through `waypoints` with the attached payload, aborting on grasp slip.
    CarryWaypoints {
        waypoints: Vec<[f64; 3]>,
        wrist: WristPose,
        exclude: Vec<String>,
        tol_m: f64,
    },
    /// Fresh depth clusters seen around the hovering hand (fingers masked, below the hand).
    HoverClusters,
    /// Fresh depth: 98th-percentile height of surfaces in the corridor swept from `start` along `horiz`
    /// (`span_m` long, `radius_m` wide), above the table and below `z_max`.
    CorridorTopZ {
        start: [f64; 3],
        horiz: [f64; 3],
        span_m: f64,
        radius_m: f64,
        z_max: f64,
    },
    /// Fresh depth: inner support height of an open receptacle.
    ReceptacleFloor {
        center: [f64; 3],
        half_extents: [f64; 3],
        yaw_rad: f64,
    },
    /// Fresh depth: the free rectangle between the walls around a receptacle or compartment center.
    ReceptacleOpening {
        center: [f64; 3],
        half_extents: [f64; 3],
    },
    /// Run another skill and return its output (composition: carry = pick + place).
    RunSkill {
        name: String,
        args: Value,
    },
    /// Objects the held payload may touch while it is set down.
    SetSupports {
        labels: Vec<String>,
    },
    /// Read tracked objects.
    ReadTags {
        labels: Vec<String>,
    },
    /// One observation search prior. Never change a measured pose.
    HintRelease {
        label: String,
        xyz: [f64; 3],
    },
    /// Tell the contact auditor the released object and its supports now rest in a stack.
    MarkSettled {
        label: Option<String>,
        release_xyz: [f64; 3],
    },
    /// Robot collision capsules after IK to the EE pose (no motion).
    CapsulesAtPose {
        xyz: [f64; 3],
        wrist: WristPose,
    },
    /// Read the arm's external joint torques and end-effector Jacobian (no motion).
    MeasurePayload,
    /// Turn the hand about its own (near-vertical) axis by `delta_yaw_rad` of world yaw with the last wrist
    /// joint alone, holding the grip point's horizontal position and tilt, pressing down with `press_n` and
    /// free to rise along the vertical. Result: `Motion`.
    WristRoll {
        delta_yaw_rad: f64,
        press_n: f64,
    },
    /// Fresh depth around `center_xy`: the top of the object's cap (its top band), the cap's centre and
    /// radius, and the radius of the lower half of the object (the body it sits on).
    MeasureCap {
        center_xy: [f64; 2],
        search_radius_m: f64,
    },
    /// Collision-check a wrist path without moving. `wrists` (one per waypoint) set the orientation
    /// per waypoint; otherwise it is interpolated from `start` to `end`.
    CheckPath {
        waypoints: Vec<[f64; 3]>,
        wrists: Option<Vec<WristPose>>,
        start: WristPose,
        end: WristPose,
        exclude: Vec<String>,
        n_samples: u32,
        min_clearance_m: f64,
    },
}

/// Result of the last primitive.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrimitiveResult {
    Done,
    Motion {
        reached: bool,
        stalled: bool,
    },
    Transit {
        waypoints: Option<Vec<[f64; 3]>>,
        min_clearance_m: f64,
        worst_link: String,
    },
    Servo {
        applied: bool,
        correction_xy: [f64; 2],
        info: Value,
    },
    PathCheck {
        ok: bool,
        detail: Value,
    },
    /// A scalar perception measurement (`None` = not observed).
    Measured {
        value: Option<f64>,
    },
    /// The free rectangle between a receptacle's walls (`None` = not enclosed or not observed).
    Opening {
        value: Option<crate::skills::place_program::Opening>,
    },
    Overhead {
        count: u64,
        t_p2: Option<f64>,
    },
    /// Capsules `[ax, ay, az, bx, by, bz, radius]` with their link names.
    Capsules {
        caps: Vec<[f64; 7]>,
        names: Vec<String>,
    },
    Clusters {
        clusters: Vec<crate::skills::pick_program::ClusterFootprint>,
    },
    SkillOutput {
        output: Value,
        held_bottom_below_ee_m: Option<f64>,
    },
    Tags {
        tags: Vec<Option<TagView>>,
    },
    /// External joint torques and the `6 x dof` EE Jacobian (row-major, linear rows first).
    JointTorques {
        tau_ext: Vec<f64>,
        jacobian: Vec<f64>,
    },
    /// A threaded cap seen from above (`None` fields: not observed).
    Cap {
        top_z: Option<f64>,
        center: Option<[f64; 2]>,
        radius_m: Option<f64>,
        body_radius_m: Option<f64>,
    },
}

/// A tracked object as the platform currently sees it.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TagView {
    pub pos_world: [f64; 3],
    pub half_extents: [f64; 3],
    pub visibility: Option<String>,
    /// Before/after image evidence that a released object reached its target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival: Option<Arrival>,
}

/// Where a released object went, from what left and what appeared in the image.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct Arrival {
    /// Its surface was seen at the target. Otherwise it is only out of sight there: it left its place,
    /// appeared nowhere else, and the target hides the point where it was released.
    pub seen: bool,
    pub at: [f64; 3],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Outcome {
    pub arm: ArmReading,
    pub result: PrimitiveResult,
}

/// What the program wants next.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum Step {
    Do {
        primitive: Primitive,
    },
    Done {
        report: Value,
    },
    Fail {
        fault: Value,
        report: Value,
    },
    /// Re-run the skill on a fresh observation with these argument overrides.
    Restart {
        overrides: Value,
    },
    /// Hand the whole skill to a platform-specific implementation not yet ported (e.g. plate scoop).
    Delegate {
        mode: String,
    },
}

impl Step {
    pub fn act(primitive: Primitive) -> Self {
        Step::Do { primitive }
    }

    pub fn fail(kind: &str, extra: Value) -> Self {
        let mut fault = serde_json::json!({ "kind": kind });
        if let (Some(f), Value::Object(e)) = (fault.as_object_mut(), extra) {
            f.extend(e);
        }
        Step::Fail {
            fault,
            report: Value::Null,
        }
    }
}

/// A resumable skill: `next(None)` starts it; afterwards it receives each primitive's outcome.
pub trait SkillProgram {
    fn next(&mut self, outcome: Option<&Outcome>) -> Step;
}

/// Wrap to `[-pi, pi)`.
pub fn wrap_angle(a: f64) -> f64 {
    use std::f64::consts::PI;
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// Of a parallel-jaw yaw and its 180-degree twin, the one closer to the home wrist yaw.
pub fn yaw_near_home(raw: f64, home_yaw: f64) -> f64 {
    let raw = wrap_angle(raw);
    let alt = wrap_angle(raw + std::f64::consts::PI);
    if wrap_angle(raw - home_yaw).abs() <= wrap_angle(alt - home_yaw).abs() {
        raw
    } else {
        alt
    }
}

/// Weigh the held load from a `MeasurePayload` result; `None` when the platform has no torque sensing.
pub fn measured_payload_kg(result: &PrimitiveResult) -> Option<f64> {
    let PrimitiveResult::JointTorques { tau_ext, jacobian } = result else {
        return None;
    };
    let dof = tau_ext.len();
    if dof == 0 || jacobian.len() != 6 * dof {
        return None;
    }
    let jac = nalgebra::DMatrix::from_row_slice(6, dof, jacobian);
    crate::motion::payload_mass_from_joint_torques(
        &jac,
        &nalgebra::DVector::from_column_slice(tau_ext),
    )
}
