//! Pick as a platform-neutral [`SkillProgram`]: chooses the grasp (centre, rim, handle, curved spine,
//! deformable ridge), the approach and grasp heights, runs the grasp, verifies the jaw is not empty,
//! and requests a bounded retry. Ported from the LIBERO Python pick with identical decisions.

use crate::motion::estimate_payload_mass_kg;
use crate::skills::plate_scoop::ScoopPick;
use crate::skills::program::{
    HeldUpdate, MotionLimits, Outcome, Primitive, PrimitiveResult, SkillProgram, Step, WristPose,
    measured_payload_kg, wrap_angle, yaw_near_home,
};
use serde::Deserialize;
use serde_json::{Value, json};

/// Jaw width (m) at or below which the gripper closed on nothing.
pub const GRIP_EMPTY_WIDTH_M: f64 = 0.0018;
/// Hover height above the object top, and minimum hover above the table (m).
const HOVER_ABOVE_TOP_M: f64 = 0.16;
const HOVER_ABOVE_TABLE_M: f64 = 0.24;
/// Extra lift after grasping (m).
const LIFT_EXTRA_M: f64 = 0.06;
/// Waypoint lift is prepended when the hand is this far below the hover height (m).
const LOW_HAND_M: f64 = 0.04;

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct AffordancePoint {
    pub xyz: [f64; 3],
    pub yaw_rad: f64,
}

/// Tracked object as the platform's tracker reports it.
#[derive(Debug, Clone, Deserialize)]
pub struct ObjectView {
    pub pos_world: [f64; 3],
    pub half_extents: [f64; 3],
    #[serde(default = "identity_quat")]
    pub quat_world: [f64; 4],
    #[serde(default)]
    pub is_thin_plate: bool,
    #[serde(default)]
    pub is_container: bool,
    #[serde(default)]
    pub is_hollow_open: bool,
    pub handle_grasp: Option<AffordancePoint>,
    pub curved_spine: Option<AffordancePoint>,
    pub deformable_ridge: Option<AffordancePoint>,
    #[serde(default)]
    pub plate_lip: Option<crate::skills::plate_scoop::PlateLip>,
}

fn identity_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct ClusterFootprint {
    pub centroid: [f64; 3],
    pub half_extents: [f64; 3],
}

/// Scene facts the platform supplies at skill start.
#[derive(Debug, Clone, Deserialize)]
pub struct PickScene {
    pub table_z: f64,
    pub gripper_max_width_m: f64,
    pub home_yaw: f64,
    pub ee_pos: [f64; 3],
    pub ee_yaw: f64,
    /// Main camera position (for view-ray depth compensation of front-face centroids).
    pub camera_xyz: Option<[f64; 3]>,
    pub clusters: Vec<ClusterFootprint>,
    pub wrist_servo_default: bool,
    /// Object held right now, used only to resolve `yaw_rad: "auto"` without a target object.
    pub held_object: Option<ObjectView>,
    /// Robot base position (reach reference for scoop direction ranking).
    #[serde(default)]
    pub arm_base_xyz: [f64; 3],
    /// End-effector home position (retreat target after a failed grasp).
    #[serde(default)]
    pub home_ee: [f64; 3],
    /// How far the fingertips reach past the grip point along the approach axis (from the robot model).
    #[serde(default)]
    pub fingertip_reach_m: f64,
    /// Main camera focal length in pixels (0 when unknown): with `camera_xyz` it gives the depth-sample spacing.
    #[serde(default)]
    pub camera_focal_px: f64,
}

impl PickScene {
    /// Spacing of the main camera's depth samples on a surface at `p` (one pixel's width there); 0 if unknown.
    pub fn depth_sample_m(&self, p: [f64; 3]) -> f64 {
        match self.camera_xyz {
            Some(c) if self.camera_focal_px > 0.0 => {
                ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()
                    / self.camera_focal_px
            }
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PickInput {
    pub label: Option<String>,
    pub object: Option<ObjectView>,
    pub scene: PickScene,
    /// The skill's raw call arguments (as sent by the VLM / composite skill).
    #[serde(default)]
    pub args: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraspMode {
    Center,
    Rim,
    Handle,
    CurvedSpine,
    Ridge,
}

impl GraspMode {
    fn name(self) -> &'static str {
        match self {
            GraspMode::Center => "center",
            GraspMode::Rim => "rim",
            GraspMode::Handle => "handle",
            GraspMode::CurvedSpine => "curved_spine",
            GraspMode::Ridge => "ridge",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Start,
    PlanTransit,
    Approach,
    Servo,
    ServoMove,
    Descend,
    Close,
    Lift,
    Weigh,
    ReleaseEmpty,
    Finished,
}

/// Parsed call arguments.
struct PickArgs {
    grasp_mode: String,
    yaw: YawArg,
    start_xyz: Option<[f64; 3]>,
    half_extents: Option<[f64; 3]>,
    offset_xyz: Option<[f64; 3]>,
    tilt_deg: Option<f64>,
    tilt_dir_rad: f64,
    grasp_z_offset: f64,
    depth_comp_m: Option<f64>,
    rim_dir_xy: Option<Value>,
    wrist_servo: Option<bool>,
    retry: u32,
    max_retries: u32,
}

#[derive(Clone, Copy)]
enum YawArg {
    Unset,
    Auto,
    Fixed(f64),
}

fn f64_at(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

fn vec3_at(v: &Value, k: &str) -> Option<[f64; 3]> {
    let a = v.get(k)?.as_array()?;
    (a.len() >= 3).then(|| {
        [
            a[0].as_f64().unwrap_or(0.0),
            a[1].as_f64().unwrap_or(0.0),
            a[2].as_f64().unwrap_or(0.0),
        ]
    })
}

impl PickArgs {
    fn parse(a: &Value) -> Self {
        let yaw = match a.get("yaw_rad") {
            None | Some(Value::Null) => YawArg::Unset,
            Some(Value::String(s)) if s.eq_ignore_ascii_case("auto") => YawArg::Auto,
            Some(v) => v.as_f64().map_or(YawArg::Unset, YawArg::Fixed),
        };
        Self {
            grasp_mode: a
                .get("grasp_mode")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase(),
            yaw,
            start_xyz: vec3_at(a, "start_xyz"),
            half_extents: vec3_at(a, "half_extents"),
            offset_xyz: vec3_at(a, "offset_xyz"),
            tilt_deg: f64_at(a, "tilt_deg"),
            tilt_dir_rad: f64_at(a, "tilt_dir_rad").unwrap_or(0.0),
            grasp_z_offset: f64_at(a, "grasp_z_offset").unwrap_or(0.0),
            depth_comp_m: f64_at(a, "depth_comp_m"),
            rim_dir_xy: a.get("rim_dir_xy").filter(|v| !v.is_null()).cloned(),
            wrist_servo: a.get("wrist_servo").and_then(Value::as_bool),
            retry: a.get("_pick_retry").and_then(Value::as_u64).unwrap_or(0) as u32,
            max_retries: a.get("max_retries").and_then(Value::as_u64).unwrap_or(2) as u32,
        }
    }
}

pub struct PickProgram {
    input: PickInput,
    args: PickArgs,
    stage: Stage,
    mode: GraspMode,
    p: [f64; 3],
    he: [f64; 3],
    yaw: Option<f64>,
    hover_z: f64,
    grasp_z: f64,
    exclude: Vec<String>,
    servo_info: Value,
    jaw_after_lift: f64,
}

/// Yaw that grips an elongated object across its minor axis.
pub(crate) fn auto_yaw(obj: &ObjectView, home_yaw: f64) -> f64 {
    let [qw, _, _, qz] = obj.quat_world;
    let mut major = 2.0 * qz.atan2(qw);
    if obj.half_extents[1] > obj.half_extents[0] + 1e-4 {
        major += 0.5 * std::f64::consts::PI;
    }
    yaw_near_home(major + 0.5 * std::f64::consts::PI, home_yaw)
}

/// Yaw tangent to the nearest neighbour so the fingers do not close toward it.
fn neighbor_clear_yaw(
    center: [f64; 2],
    clusters: &[ClusterFootprint],
    home_yaw: f64,
) -> Option<f64> {
    const IGNORE_SELF_M: f64 = 0.035;
    const NEAR_GAP_M: f64 = 0.14;
    let mut nearest: Option<[f64; 2]> = None;
    let mut gap_best = NEAR_GAP_M;
    for c in clusters {
        let v = [center[0] - c.centroid[0], center[1] - c.centroid[1]];
        let d = v[0].hypot(v[1]);
        if d < IGNORE_SELF_M {
            continue;
        }
        let gap = d - c.half_extents[0].max(c.half_extents[1]);
        if gap < gap_best {
            gap_best = gap;
            nearest = Some([v[0] / d, v[1] / d]);
        }
    }
    let u = nearest?;
    Some(yaw_near_home(
        u[1].atan2(u[0]) + 0.5 * std::f64::consts::PI,
        home_yaw,
    ))
}

/// Rank eight rim directions. For recessed targets vary the pinch after a missed grasp.
fn clear_rim_dir(center: [f64; 3], radius: f64, scene: &PickScene, retry: u32) -> [f64; 2] {
    use std::f64::consts::PI;
    let home_yaw = scene.home_yaw;
    // A cluster whose footprint holds the rim plus the open jaws straddling it is a recess around the
    // target (a drawer, a bin), not the target or a neighbour. Treating it as a solid disk would mask all
    // smaller obstacles in the clearance score.
    let jaw_reach = radius + 0.5 * scene.gripper_max_width_m;
    let enclosing = |c: &ClusterFootprint| {
        (0..2).all(|i| (center[i] - c.centroid[i]).abs() + jaw_reach < c.half_extents[i])
            && (center[2] - c.centroid[2]).abs() <= c.half_extents[2]
    };
    let recessed = scene.clusters.iter().any(enclosing);
    let approach = (center[1] - scene.home_ee[1]).atan2(center[0] - scene.home_ee[0]);
    let mut candidates = [(f64::NEG_INFINITY, [0.0, -1.0]); 8];
    for (k, candidate) in candidates.iter_mut().enumerate() {
        let ang = -0.5 * PI + k as f64 * 0.25 * PI;
        let u = [ang.cos(), ang.sin()];
        let rim = [center[0] + u[0] * radius, center[1] + u[1] * radius];
        let mut min_clear: f64 = 1.0;
        for c in &scene.clusters {
            if enclosing(c) {
                continue;
            }
            if (c.centroid[0] - center[0]).hypot(c.centroid[1] - center[1])
                < (radius * 0.65).max(0.03)
            {
                continue;
            }
            let reach = c.half_extents[0].max(c.half_extents[1]);
            min_clear =
                min_clear.min((rim[0] - c.centroid[0]).hypot(rim[1] - c.centroid[1]) - reach);
        }
        let raw = wrap_angle(ang);
        let alt = wrap_angle(ang + PI);
        let yaw_cost = wrap_angle(raw - home_yaw)
            .abs()
            .min(wrap_angle(alt - home_yaw).abs());
        // In a recess prefer an oblique pinch on the far rim, avoiding
        // finger alignment with the sides. Nearby obstacles still cost clearance.
        let score = if recessed {
            min_clear.min(radius) + radius * ((ang - approach).cos() + (2.0 * ang).sin().abs())
        } else {
            min_clear.min(0.20) - 0.015 * yaw_cost
        };
        *candidate = (score, u);
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let rank = (retry as usize).min(candidates.len() - 1);
    candidates[rank].1
}

/// Compact spheroids (fruit, balls) roll once released.
pub fn is_rolling_spheroid(he: [f64; 3]) -> bool {
    let (hx, hy, hz) = (he[0].max(1e-4), he[1].max(1e-4), he[2].max(1e-4));
    let (max_xy, min_xy) = (hx.max(hy), hx.min(hy));
    max_xy / min_xy <= 1.28 && 2.0 * max_xy <= 0.098 && (0.52..=1.45).contains(&(hz / max_xy))
}

fn unit2(v: &Value) -> Option<[f64; 2]> {
    let a = v.as_array()?;
    let (x, y) = (a.first()?.as_f64()?, a.get(1)?.as_f64()?);
    let n = x.hypot(y);
    (x.is_finite() && y.is_finite() && n > 1e-6).then(|| [x / n, y / n])
}

impl PickProgram {
    pub fn new(input: PickInput) -> Self {
        let args = PickArgs::parse(&input.args);
        Self {
            input,
            args,
            stage: Stage::Start,
            mode: GraspMode::Center,
            p: [0.0; 3],
            he: [0.0; 3],
            yaw: None,
            hover_z: 0.0,
            grasp_z: 0.0,
            exclude: Vec::new(),
            servo_info: json!({ "applied": false }),
            jaw_after_lift: 0.0,
        }
    }

    fn wrist(&self, with_tilt: bool) -> WristPose {
        WristPose {
            yaw_rad: self.yaw,
            tilt_deg: if with_tilt { self.args.tilt_deg } else { None },
            tilt_dir_rad: if with_tilt {
                self.args.tilt_dir_rad
            } else {
                0.0
            },
        }
    }

    fn resolve_yaw(&self, obj: Option<&ObjectView>) -> Option<f64> {
        let s = &self.input.scene;
        match self.args.yaw {
            YawArg::Unset => None,
            YawArg::Fixed(v) => Some(v),
            YawArg::Auto => match obj.or(s.held_object.as_ref()) {
                Some(o) => Some(auto_yaw(o, s.home_yaw)),
                None => Some(s.ee_yaw),
            },
        }
    }

    /// Decide grasp point, mode, yaw and heights. Returns the first primitives or a fault / delegation.
    fn start(&mut self) -> Result<Vec<Primitive>, Step> {
        let s = self.input.scene.clone();
        let obj = self.input.object.clone();
        let a = &self.args;
        let mut p = match (a.start_xyz, &obj) {
            (Some(xyz), _) => xyz,
            (None, Some(o)) => {
                let mut q = o.pos_world;
                if let Some(off) = a.offset_xyz {
                    (0..3).for_each(|i| q[i] += off[i]);
                }
                q
            }
            (None, None) => return Err(Step::fail("TrackingLost", json!({}))),
        };
        let obj = if a.start_xyz.is_some() { None } else { obj };
        let he = match (&obj, a.half_extents) {
            (Some(o), _) => o.half_extents,
            (None, Some(h)) => h,
            (None, None) => [0.0, 0.0, (p[2] - s.table_z).max(0.005)],
        };
        let hz = he[2];
        let min_w = 2.0 * he[0].min(he[1]);
        let gm = a.grasp_mode.as_str();
        let (rim_req, handle_req) = (gm == "rim", gm == "handle");
        let wide = min_w > s.gripper_max_width_m;
        let scoop = matches!(gm, "plate_scoop" | "scoop")
            || (!rim_req && !handle_req && obj.as_ref().is_some_and(|o| o.is_thin_plate) && wide);
        if scoop {
            return Err(Step::Delegate {
                mode: "plate_scoop".into(),
            });
        }
        // A missed handle can leave an exposed lip as the only viable pinch.
        // Require an observed opening before changing grasp families.
        let recover_rim =
            handle_req && a.retry > 0 && wide && obj.as_ref().is_some_and(|o| o.is_hollow_open);
        let use_rim = recover_rim
            || rim_req
            || (!handle_req
                && obj
                    .as_ref()
                    .is_some_and(|o| o.is_container || o.is_hollow_open)
                && wide);
        let rolling = min_w > 0.03 && is_rolling_spheroid(he);
        let mut yaw = self.resolve_yaw(obj.as_ref());
        let mut rim_offset = [0.0, 0.0];
        let mut mode = if use_rim {
            GraspMode::Rim
        } else {
            GraspMode::Center
        };

        let handle = obj.as_ref().and_then(|o| o.handle_grasp);
        let spine = obj.as_ref().and_then(|o| o.curved_spine);
        let ridge = obj.as_ref().and_then(|o| o.deformable_ridge);
        if let (true, Some(h)) = (handle_req && !recover_rim, handle) {
            rim_offset = [h.xyz[0] - p[0], h.xyz[1] - p[1]];
            p = h.xyz;
            yaw = yaw.or(Some(h.yaw_rad));
            mode = GraspMode::Handle;
        } else if let (false, Some(sp), "" | "spine" | "curved_spine") = (use_rim, spine, gm) {
            let sz = [sp.xyz[0], sp.xyz[1], sp.xyz[2].max(s.table_z + 0.012)];
            rim_offset = [sz[0] - p[0], sz[1] - p[1]];
            p = sz;
            if matches!(a.yaw, YawArg::Unset | YawArg::Auto) {
                yaw = Some(yaw_near_home(sp.yaw_rad, s.home_yaw));
            }
            mode = GraspMode::CurvedSpine;
        } else if let (false, Some(rg), "" | "ridge") = (use_rim, ridge, gm) {
            rim_offset = [rg.xyz[0] - p[0], rg.xyz[1] - p[1]];
            p = rg.xyz;
            yaw = yaw.or(Some(rg.yaw_rad));
            mode = GraspMode::Ridge;
        } else if let (Some(o), false) = (&obj, use_rim) {
            if let Some(cam) = s.camera_xyz.filter(|_| !o.is_hollow_open) {
                let (dx, dy) = (p[0] - cam[0], p[1] - cam[1]);
                let n = dx.hypot(dy);
                if n > 1e-6 {
                    let comp = a
                        .depth_comp_m
                        .unwrap_or_else(|| 0.015f64.min(0.30 * he[0].min(he[1])));
                    p[0] += dx / n * comp;
                    p[1] += dy / n * comp;
                }
            }
            if yaw.is_none() {
                yaw = if he[0].max(he[1]) > 1.25 * he[0].min(he[1]).max(1e-4) {
                    Some(auto_yaw(o, s.home_yaw))
                } else {
                    neighbor_clear_yaw([p[0], p[1]], &s.clusters, s.home_yaw)
                };
            }
        }
        if handle_req && mode == GraspMode::Center {
            mode = GraspMode::Handle; // reported as handle even without a handle affordance
        }

        let hint = if a.retry == 0 && (use_rim || mode == GraspMode::Center) {
            vec3_at(&self.input.args, "_contact_point")
                .map(|pt| {
                    let center = obj.as_ref().map_or(p, |o| o.pos_world);
                    crate::proposals::contact_hint(center, he, pt, use_rim)
                        .ok_or_else(|| Step::fail("ContactOutsideTarget", json!({})))
                })
                .transpose()?
        } else {
            None
        };
        if !use_rim {
            if let Some(offset) = hint {
                rim_offset = offset;
                p[0] += offset[0];
                p[1] += offset[1];
            }
        }
        if use_rim {
            let rad = (0.78 * he[0].min(he[1])).max(0.016);
            if rad <= 0.016 && he[0].min(he[1]) <= 0.0 {
                return Err(Step::fail("InvalidTarget", json!({})));
            }
            let u = match &a.rim_dir_xy {
                Some(v) => {
                    let first = unit2(v).ok_or_else(|| Step::fail("InvalidTarget", json!({})))?;
                    if a.retry == 0 {
                        first
                    } else {
                        // Skip the failed sector. Rank remaining directions by
                        // measured clearance, leaving downstream sweeps intact.
                        (0..8)
                            .map(|rank| clear_rim_dir(p, rad, &s, rank))
                            .filter(|d| d[0] * first[0] + d[1] * first[1] < 0.92)
                            .nth((a.retry - 1) as usize)
                            .ok_or_else(|| Step::fail("NoRimCandidate", json!({})))?
                    }
                }
                None => hint.unwrap_or_else(|| clear_rim_dir(p, rad, &s, a.retry)),
            };
            rim_offset = [u[0] * rad, u[1] * rad];
            p[0] += rim_offset[0];
            p[1] += rim_offset[1];
            yaw = yaw.or(Some(yaw_near_home(u[1].atan2(u[0]), s.home_yaw)));
        }

        let spine_or_ridge = matches!(mode, GraspMode::CurvedSpine | GraspMode::Ridge);
        self.hover_z = (p[2] + hz + HOVER_ABOVE_TOP_M).max(s.table_z + HOVER_ABOVE_TABLE_M);
        let top_pinch_floor = if hz >= 0.055 && !spine_or_ridge {
            p[2] + hz - 0.028
        } else {
            s.table_z + 0.008
        };
        self.grasp_z = if use_rim {
            (s.table_z + 0.018).max(p[2] + hz - 0.016 + a.grasp_z_offset)
        } else {
            let lift = match mode {
                GraspMode::CurvedSpine => -0.004,
                GraspMode::Ridge => 0.0,
                _ => 0.012f64.min(hz * 0.15),
            };
            (s.table_z + 0.008)
                .max(top_pinch_floor)
                .max(p[2] + lift + a.grasp_z_offset)
        };
        self.mode = mode;
        self.p = p;
        self.he = he;
        self.yaw = yaw;
        self.exclude = self.input.label.clone().into_iter().collect();
        Ok(vec![
            Primitive::ClearHeld,
            Primitive::SetHeld(HeldUpdate {
                rolling: Some(rolling),
                rim_offset_xy: Some(rim_offset),
                ..Default::default()
            }),
            Primitive::Phase {
                name: "approach".into(),
            },
            Primitive::Grip {
                closed: false,
                settle_steps: 8,
            },
            Primitive::PlanTransit {
                xy: [p[0], p[1]],
                hover_z: self.hover_z,
                exclude: self.exclude.clone(),
            },
        ])
    }

    fn servo_eligible(&self) -> bool {
        let wants = self
            .args
            .wrist_servo
            .unwrap_or(self.input.scene.wrist_servo_default);
        wants && self.mode == GraspMode::Center && self.args.tilt_deg.is_none()
    }

    fn descend(&mut self) -> Vec<Primitive> {
        self.stage = Stage::Descend;
        vec![
            Primitive::Phase {
                name: "grasp_close".into(),
            },
            Primitive::MoveTo {
                xyz: [self.p[0], self.p[1], self.grasp_z],
                wrist: self.wrist(true),
                allow_contact_stall: true,
                limits: MotionLimits {
                    tol_m: Some(0.003),
                    ..Default::default()
                },
            },
        ]
    }

    fn report(&self) -> Value {
        json!({
            "grasp_mode": self.mode.name(),
            "jaw_width_m": (self.jaw_after_lift * 1e4).round() / 1e4,
            "recovery_attempts": self.args.retry,
            "wrist_servo": self.servo_info,
        })
    }
}

/// Primitive queue + stage machine.
pub struct QueuedPick {
    program: PickProgram,
    queue: std::collections::VecDeque<Primitive>,
    /// Wide thin plates switch to the oblique scoop program.
    scoop: Option<ScoopPick>,
}

impl QueuedPick {
    pub fn new(input: PickInput) -> Self {
        Self {
            program: PickProgram::new(input),
            queue: Default::default(),
            scoop: None,
        }
    }
}

fn emit(queue: &mut std::collections::VecDeque<Primitive>, prims: Vec<Primitive>) -> Step {
    queue.extend(prims);
    Step::act(
        queue
            .pop_front()
            .expect("emit requires at least one primitive"),
    )
}

impl SkillProgram for QueuedPick {
    fn next(&mut self, outcome: Option<&Outcome>) -> Step {
        if let Some(scoop) = self.scoop.as_mut() {
            return scoop.next(outcome);
        }
        if let Some(p) = self.queue.pop_front() {
            return Step::act(p);
        }
        let pg = &mut self.program;
        match (pg.stage, outcome.map(|o| (&o.arm, &o.result))) {
            (Stage::Start, _) => match pg.start() {
                Ok(prims) => {
                    pg.stage = Stage::PlanTransit;
                    emit(&mut self.queue, prims)
                }
                Err(Step::Delegate { .. }) => {
                    pg.stage = Stage::Finished;
                    self.scoop
                        .insert(ScoopPick::new(pg.input.clone()))
                        .next(None)
                }
                Err(step) => {
                    pg.stage = Stage::Finished;
                    step
                }
            },
            (
                Stage::PlanTransit,
                Some((
                    arm,
                    PrimitiveResult::Transit {
                        waypoints,
                        min_clearance_m,
                        worst_link,
                    },
                )),
            ) => {
                let Some(mut wps) = waypoints.clone() else {
                    pg.stage = Stage::Finished;
                    return Step::fail(
                        "TransitBlocked",
                        json!({
                            "link": worst_link,
                            "clearance_m": (min_clearance_m * 1e4).round() / 1e4,
                            "xy": [pg.p[0], pg.p[1]],
                        }),
                    );
                };
                if arm.ee_pos[2] < pg.hover_z - LOW_HAND_M {
                    wps.insert(0, [arm.ee_pos[0], arm.ee_pos[1], pg.hover_z]);
                }
                if let Some(last) = wps.last() {
                    pg.hover_z = last[2];
                }
                pg.stage = Stage::Approach;
                let wrist = pg.wrist(true);
                let exclude = pg.exclude.clone();
                emit(
                    &mut self.queue,
                    vec![Primitive::MoveWaypoints {
                        waypoints: wps,
                        wrist,
                        exclude,
                    }],
                )
            }
            (Stage::Approach, Some((_, PrimitiveResult::Motion { reached, stalled }))) => {
                if !reached {
                    pg.stage = Stage::Finished;
                    return Step::fail(
                        if *stalled {
                            "SweptCollision"
                        } else {
                            "UnreachablePose"
                        },
                        json!({}),
                    );
                }
                if pg.servo_eligible() {
                    pg.stage = Stage::Servo;
                    let use_rim = pg.mode == GraspMode::Rim;
                    return emit(
                        &mut self.queue,
                        vec![Primitive::WristServo {
                            expected_xyz: pg.p,
                            use_rim,
                        }],
                    );
                }
                let prims = pg.descend();
                emit(&mut self.queue, prims)
            }
            (
                Stage::Servo,
                Some((
                    _,
                    PrimitiveResult::Servo {
                        applied,
                        correction_xy,
                        info,
                    },
                )),
            ) => {
                pg.servo_info = info.clone();
                if *applied {
                    pg.p[0] += correction_xy[0];
                    pg.p[1] += correction_xy[1];
                    pg.stage = Stage::ServoMove;
                    let wrist = WristPose {
                        yaw_rad: pg.yaw,
                        tilt_deg: None,
                        tilt_dir_rad: 0.0,
                    };
                    let xyz = [pg.p[0], pg.p[1], pg.hover_z];
                    return emit(
                        &mut self.queue,
                        vec![Primitive::MoveTo {
                            xyz,
                            wrist,
                            allow_contact_stall: true,
                            limits: MotionLimits::steps(30),
                        }],
                    );
                }
                let prims = pg.descend();
                emit(&mut self.queue, prims)
            }
            (Stage::ServoMove, Some(_)) => {
                let prims = pg.descend();
                emit(&mut self.queue, prims)
            }
            (Stage::Descend, Some((_, PrimitiveResult::Motion { reached, stalled }))) => {
                if !(*reached || *stalled) {
                    pg.stage = Stage::Finished;
                    return Step::fail("UnreachablePose", json!({}));
                }
                pg.stage = Stage::Close;
                emit(
                    &mut self.queue,
                    vec![Primitive::Grip {
                        closed: true,
                        settle_steps: 18,
                    }],
                )
            }
            (Stage::Close, Some((arm, _))) => {
                let obj_center_z = pg
                    .input
                    .object
                    .as_ref()
                    .filter(|_| pg.args.start_xyz.is_none())
                    .map_or(pg.p[2], |o| o.pos_world[2]);
                let held = HeldUpdate {
                    payload_mass_kg: Some(estimate_payload_mass_kg(pg.he, false)),
                    half_extents: Some(pg.he),
                    bottom_below_ee_m: Some(arm.ee_pos[2] - (obj_center_z - pg.he[2])),
                    ..Default::default()
                };
                pg.stage = Stage::Lift;
                let xyz = [pg.p[0], pg.p[1], pg.hover_z + LIFT_EXTRA_M];
                let wrist = pg.wrist(true);
                emit(
                    &mut self.queue,
                    vec![
                        Primitive::SetHeld(held),
                        Primitive::Phase {
                            name: "carry".into(),
                        },
                        Primitive::MoveTo {
                            xyz,
                            wrist,
                            allow_contact_stall: true,
                            limits: MotionLimits::default(),
                        },
                    ],
                )
            }
            (Stage::Lift, Some((arm, _))) => {
                pg.jaw_after_lift = arm.jaw_width_m;
                if arm.jaw_width_m <= GRIP_EMPTY_WIDTH_M {
                    pg.stage = Stage::ReleaseEmpty;
                    return emit(
                        &mut self.queue,
                        vec![
                            Primitive::Grip {
                                closed: false,
                                settle_steps: 8,
                            },
                            Primitive::ClearHeld,
                        ],
                    );
                }
                pg.stage = Stage::Weigh;
                emit(&mut self.queue, vec![Primitive::MeasurePayload])
            }
            (Stage::Weigh, Some((_, result))) => {
                pg.stage = Stage::Finished;
                let mass = measured_payload_kg(result).map(|m| m.max(0.0));
                let mut report = pg.report();
                report["payload_mass_kg"] = json!(mass.map(|m| (m * 1e3).round() / 1e3));
                let held = HeldUpdate {
                    label: pg.input.label.clone(),
                    initial_jaw_width_m: Some(pg.jaw_after_lift),
                    payload_mass_kg: mass,
                    ..Default::default()
                };
                Step::Done {
                    report: json!({ "report": report, "held": held }),
                }
            }
            (Stage::ReleaseEmpty, Some(_)) => {
                pg.stage = Stage::Finished;
                if pg.args.retry < pg.args.max_retries {
                    return Step::Restart {
                        overrides: json!({
                            "grasp_z_offset": pg.args.grasp_z_offset - 0.002,
                            "wrist_servo": true,
                            "_pick_retry": pg.args.retry + 1,
                        }),
                    };
                }
                Step::Fail {
                    fault: json!({
                        "kind": "GripperEmpty",
                        "jaw_width_m": (pg.jaw_after_lift * 1e4).round() / 1e4,
                        "retries": pg.args.retry,
                    }),
                    report: json!({ "grasp_mode": pg.mode.name() }),
                }
            }
            (stage, _) => {
                pg.stage = Stage::Finished;
                Step::fail("ProtocolError", json!({ "stage": format!("{stage:?}") }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skills::program::ArmReading;

    fn input(args: Value) -> PickInput {
        serde_json::from_value(json!({
            "label": "can",
            "object": { "pos_world": [0.1, 0.0, 0.85], "half_extents": [0.03, 0.03, 0.05] },
            "scene": {
                "table_z": 0.80, "gripper_max_width_m": 0.08, "home_yaw": 0.0,
                "ee_pos": [0.0, 0.0, 1.1], "ee_yaw": 0.0, "camera_xyz": null,
                "clusters": [], "wrist_servo_default": false, "held_object": null
            },
            "args": args,
        }))
        .unwrap()
    }

    #[test]
    fn missed_rim_moves_to_another_sector() {
        let mut poses = Vec::new();
        for retry in 0..3 {
            let mut prog = PickProgram::new(input(
                json!({"grasp_mode":"rim","rim_dir_xy":[1.,0.],"_pick_retry":retry}),
            ));
            assert!(prog.start().is_ok());
            assert!(!poses.contains(&prog.p));
            poses.push(prog.p);
        }
        assert!(poses[0][0] > 0.1);
    }

    #[test]
    fn handle_retry_requires_visible_opening_to_switch() {
        for hollow in [false, true] {
            let mut request = input(json!({"grasp_mode":"handle","_pick_retry":1}));
            let obj = request.object.as_mut().unwrap();
            obj.is_hollow_open = hollow;
            obj.half_extents = [0.09, 0.09, 0.025];
            let mut prog = PickProgram::new(request);
            assert!(prog.start().is_ok());
            assert_eq!(matches!(prog.mode, GraspMode::Rim), hollow);
        }
    }

    #[test]
    fn recessed_rim_follows_approach_and_avoids_obstacles() {
        let mut scene = input(json!({})).scene;
        let center = [0.1, -0.1, 0.9];
        scene.clusters.push(ClusterFootprint {
            centroid: center,
            half_extents: [0.2, 0.2, 0.1],
        });
        let u = clear_rim_dir(center, 0.04, &scene, 0);
        assert!(u[0] > 0.6 && u[1] < -0.6);
        assert_ne!(u, clear_rim_dir(center, 0.04, &scene, 1));
        scene.clusters.push(ClusterFootprint {
            centroid: [0.13, -0.13, 0.9],
            half_extents: [0.035; 3],
        });
        assert_ne!(clear_rim_dir(center, 0.04, &scene, 0), u);
        scene.clusters.pop();
        scene.home_ee = [0.2, -0.2, 1.1];
        let u = clear_rim_dir(center, 0.04, &scene, 0);
        assert!(u[0] < -0.6 && u[1] > 0.6);
    }

    fn arm(z: f64, jaw: f64) -> ArmReading {
        ArmReading {
            ee_pos: [0.1, 0.0, z],
            ee_yaw: 0.0,
            jaw_width_m: jaw,
            ..Default::default()
        }
    }

    fn drive(prog: &mut QueuedPick, jaw_after_lift: f64) -> Vec<Step> {
        let mut steps = vec![prog.next(None)];
        for _ in 0..40 {
            let Step::Do { primitive } = steps.last().unwrap() else {
                break;
            };
            let result = match primitive {
                Primitive::PlanTransit { xy, hover_z, .. } => PrimitiveResult::Transit {
                    waypoints: Some(vec![[xy[0], xy[1], *hover_z]]),
                    min_clearance_m: 0.05,
                    worst_link: "none".into(),
                },
                Primitive::MoveWaypoints { .. } | Primitive::MoveTo { .. } => {
                    PrimitiveResult::Motion {
                        reached: true,
                        stalled: false,
                    }
                }
                _ => PrimitiveResult::Done,
            };
            let out = Outcome {
                arm: arm(1.1, jaw_after_lift),
                result,
            };
            steps.push(prog.next(Some(&out)));
        }
        steps
    }

    #[test]
    fn centre_pick_grasps_low_on_a_short_object_and_reports_held() {
        let mut prog = QueuedPick::new(input(json!({})));
        let steps = drive(&mut prog, 0.05);
        let descend = steps.iter().find_map(|s| match s {
            Step::Do {
                primitive:
                    Primitive::MoveTo {
                        xyz,
                        allow_contact_stall: true,
                        limits,
                        ..
                    },
            } if limits.max_steps.is_none() => Some(*xyz),
            _ => None,
        });
        // grasp z = max(table + 8 mm, centre + min(12 mm, 15% of half height)).
        assert!((descend.unwrap()[2] - (0.85 + 0.0075)).abs() < 1e-9);
        assert!(matches!(steps.last(), Some(Step::Done { .. })));
    }

    #[test]
    fn empty_jaw_retries_lower_then_fails() {
        let steps = drive(&mut QueuedPick::new(input(json!({}))), 0.001);
        let Some(Step::Restart { overrides }) = steps.last() else {
            panic!("expected restart")
        };
        assert_eq!(overrides["_pick_retry"], 1);
        let steps = drive(
            &mut QueuedPick::new(input(json!({ "_pick_retry": 2 }))),
            0.001,
        );
        assert!(
            matches!(steps.last(), Some(Step::Fail { fault, .. }) if fault["kind"] == "GripperEmpty")
        );
    }

    #[test]
    fn wide_thin_plate_switches_to_scoop() {
        let mut i = input(json!({}));
        i.object.as_mut().unwrap().half_extents = [0.12, 0.12, 0.01];
        i.object.as_mut().unwrap().is_thin_plate = true;
        let mut pick = QueuedPick::new(i);
        let mut ops = Vec::new();
        let mut step = pick.next(None);
        while let Step::Do { primitive } = &step {
            ops.push(
                serde_json::to_value(primitive).unwrap()["op"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            );
            if ops.len() > 3 {
                break;
            }
            let result = match primitive {
                Primitive::CheckPath { .. } => PrimitiveResult::PathCheck {
                    ok: false,
                    detail: json!({}),
                },
                _ => PrimitiveResult::Done,
            };
            step = pick.next(Some(&Outcome {
                arm: arm(1.0, 0.0),
                result,
            }));
        }
        assert_eq!(&ops[..3], ["clear_held", "set_held", "capture_scene"]);
        assert!(ops[3..].iter().all(|o| o == "check_path"));
    }
}
