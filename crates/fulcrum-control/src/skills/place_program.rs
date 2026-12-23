//! `place` (top-down or along an approach direction, with plate-scoop holds, slip aborts, hover
//! re-centring, collision-checked descent and spiral insertion) and `carry` / `insert` (choose the drop
//! point on/in the target, then compose pick + place and verify where the object came to rest) as
//! [`SkillProgram`]s. Ported from the LIBERO Python place skill with identical decisions.

use crate::skills::contact_program::{
    Queue, V3, arg_f, arm, done, grip, home, limits, motion, motion_fault, mv, protocol_error,
    resolve_yaw, round4, scale, sub, unit_json,
};
use crate::skills::pick_program::{
    ClusterFootprint, GRIP_EMPTY_WIDTH_M, PickScene, is_rolling_spheroid,
};
use crate::skills::program::{
    ArmReading, Arrival, MotionLimits, Outcome, Primitive, PrimitiveResult, SkillProgram, Step,
    TagView, WristPose, wrap_angle, yaw_near_home,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;

mod feedback;
mod fit;
mod surface;

pub use fit::Opening;
use fit::{Fit, Footprint};

const SEAT_CLEARANCE_M: f64 = 0.008; // release gap above the measured floor
const FIT_MAX_HALF_THICKNESS_M: f64 = 0.036; // thicker payloads are held by an edge, not across their center
const FIT_SETTLE_TOL_M: f64 = 0.003; // hand error allowed above a slot with millimetres of play
const FIT_DEFLECT_M: f64 = 0.004; // pushed this far aside while entering: the payload touches a wall
const FIT_ENTRY_M: f64 = 0.020; // depth below the rim at which a free entry is confirmed
const FIT_ENTRY_STEP_M: f64 = 0.0035; // descent per control step, to bound a blocked push
const FIT_SHIFT_M: f64 = 0.006; // step away from a wall felt on the way in
const FIT_MAX_TRIES: u32 = 3;
const EDGE_PROBE_MARGIN_M: f64 = 0.03; // start the anchor-edge probe this far outside its box
const SPIRAL_RADII_M: [f64; 2] = [0.0045, 0.009];

/// The platform's held-object state at place start.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct HeldView {
    pub label: Option<String>,
    #[serde(default)]
    pub rim_offset_xy: [f64; 2],
    pub half_extents: Option<[f64; 3]>,
    pub bottom_below_ee_m: Option<f64>,
    #[serde(default)]
    pub rolling: bool,
    /// `[yaw, tilt_deg, tilt_dir, outward_x, outward_y]` of an oblique plate-scoop hold.
    pub plate_scoop: Option<[f64; 5]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlaceInput {
    pub scene: PickScene,
    pub held: HeldView,
    #[serde(default)]
    pub supports: Vec<String>,
    pub workspace_min: [f64; 3],
    #[serde(default)]
    pub args: Value,
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn arg_xyz(args: &Value, key: &str) -> Option<V3> {
    let a = args.get(key)?.as_array()?;
    let x: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
    (x.len() >= 3).then(|| [x[0], x[1], x[2]])
}

fn norm2(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// Deterministic 2D spiral micro-search offsets for clearing tight receptacle divider lips.
fn spiral_offsets() -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    for rad in SPIRAL_RADII_M {
        for k in 0..4 {
            let ang = k as f64 * (0.5 * std::f64::consts::PI)
                + if rad > 0.006 {
                    0.25 * std::f64::consts::PI
                } else {
                    0.0
                };
            out.push([rad * ang.cos(), rad * ang.sin()]);
        }
    }
    out
}

/// XY correction that centres the held plate (seen as the elevated wide cluster near the hand) over the
/// target, bounded to 52 mm.
fn plate_hover_correction(
    clusters: &[ClusterFootprint],
    ee: V3,
    target_xy: [f64; 2],
    table_z: f64,
) -> [f64; 2] {
    let mut best: Option<[f64; 2]> = None;
    let mut best_score = -1e9;
    for cl in clusters {
        let c = cl.centroid;
        let max_r = cl.half_extents[0].max(cl.half_extents[1]);
        if c[2] < table_z + 0.052 || max_r < 0.055 {
            continue;
        }
        let d_ee = norm2([c[0] - ee[0], c[1] - ee[1]]);
        if d_ee > 0.18 {
            continue;
        }
        let score = max_r + 0.35 * (c[2] - table_z) - 0.25 * d_ee;
        if score > best_score {
            best_score = score;
            best = Some([c[0], c[1]]);
        }
    }
    let Some(b) = best else { return [0.0, 0.0] };
    let raw = [target_xy[0] - b[0], target_xy[1] - b[1]];
    let mag = norm2(raw);
    if mag > 0.052 {
        let k = 0.052 / mag;
        return [raw[0] * k, raw[1] * k];
    }
    raw
}

fn collision_fault(e: &Value) -> Value {
    let f = |k: &str| e.get(k).cloned().unwrap_or(Value::Null);
    json!({
        "kind": "WristSweptCollision",
        "colliding_link": f("colliding_link"),
        "obstacle_id": f("obstacle_id"),
        "collision_z_m": f("collision_z_m"),
        "clearance_m": f("clearance_m"),
        "message": f("message"),
    })
}

// ---------------------------------------------------------------------------------------------
// place
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum PlaceStage {
    Start,
    Route(usize),
    Transit,
    Carried,
    Rehover,
    Hover,
    Recentre,
    /// Holding still above a tight slot.
    Settle,
    /// Lowering the payload just past the rim to feel whether it is clear of the walls.
    Enter,
    Descent,
    Touch,
    Spiral(usize),
    RollGrip,
    Opening {
        directional: bool,
        retry: bool,
    },
    DirCorridor,
    DirHigh,
    DirEntry,
    DirSeat,
    DirLower,
    Finish,
    Finished,
}

pub struct Place {
    inp: PlaceInput,
    stage: PlaceStage,
    q: Queue,
    dst: V3,
    yaw: Option<f64>,
    tilt: Option<f64>,
    tilt_dir: f64,
    scoop: Option<[f64; 5]>,
    center_hover_z: f64,
    hover_z: f64,
    fit_tries: u32,
    target_z: f64,
    exclude: Vec<String>,
    routes: Vec<(f64, Vec<V3>)>,
    route_ids: Vec<usize>,
    route_end: WristPose,
    release_xyz: V3,
    /// Something was still between the fingers when they were told to open.
    held_at_release: bool,
    // directional
    ad: V3,
    floor_z: f64,
    entry: V3,
    high_entry: V3,
}

impl Place {
    pub fn new(inp: PlaceInput) -> Self {
        Self {
            inp,
            stage: PlaceStage::Start,
            q: Queue::default(),
            dst: [0.0; 3],
            yaw: None,
            tilt: None,
            tilt_dir: 0.0,
            scoop: None,
            center_hover_z: 0.0,
            hover_z: 0.0,
            fit_tries: 0,
            target_z: 0.0,
            exclude: Vec::new(),
            routes: Vec::new(),
            route_ids: vec![],
            route_end: WristPose::default(),
            release_xyz: [0.0; 3],
            held_at_release: false,
            ad: [0.0; 3],
            floor_z: 0.0,
            entry: [0.0; 3],
            high_entry: [0.0; 3],
        }
    }

    fn w(&self) -> WristPose {
        WristPose {
            yaw_rad: self.yaw,
            tilt_deg: self.tilt,
            tilt_dir_rad: self.tilt_dir,
        }
    }

    fn move_held(&self, xyz: V3, lim: MotionLimits, stall: bool) -> Primitive {
        Primitive::MoveTo {
            xyz,
            wrist: self.w(),
            allow_contact_stall: stall,
            limits: lim,
        }
    }

    fn slip_fault(&self) -> Step {
        Step::Fail {
            fault: json!({ "kind": "MidTransitSlip", "label": self.inp.held.label }),
            report: json!({ "steps": null }),
        }
    }

    fn start(&mut self) -> Step {
        let (a, s, h) = (&self.inp.args, &self.inp.scene, &self.inp.held);
        let Some(xyz) = arg_xyz(a, "xyz") else {
            return Step::fail("InvalidTarget", json!({}));
        };
        self.dst = [
            xyz[0] + h.rim_offset_xy[0],
            xyz[1] + h.rim_offset_xy[1],
            xyz[2],
        ];
        self.yaw = resolve_yaw(a, None, s);
        self.tilt = arg_f(a, "tilt_deg");
        self.tilt_dir = arg_f(a, "tilt_dir_rad").unwrap_or(0.0);
        self.scoop = h.plate_scoop;
        if let (Some(sc), None) = (self.scoop, self.tilt) {
            (self.yaw, self.tilt, self.tilt_dir) = (Some(sc[0]), Some(sc[1]), sc[2]);
        }
        if a.get("approach_dir").is_some_and(|v| !v.is_null()) {
            return self.directional_start();
        }
        let scoop = self.scoop.is_some();
        let (s, h) = (&self.inp.scene, &self.inp.held);
        let dst = self.dst;
        self.center_hover_z = (dst[2] + if scoop { 0.15 } else { 0.16 })
            .max(s.table_z + if scoop { 0.212 } else { 0.28 });
        self.hover_z = self.center_hover_z;
        self.exclude = h
            .label
            .iter()
            .chain(&self.inp.supports)
            .filter(|l| !l.is_empty())
            .cloned()
            .collect();
        let ee = s.ee_pos;
        let mut prims = vec![Primitive::ClearSlip, Primitive::CaptureScene];
        if h.half_extents.is_some() {
            let center = [
                ee[0] - h.rim_offset_xy[0],
                ee[1] - h.rim_offset_xy[1],
                ee[2] - if scoop { 0.092 } else { 0.010 },
            ];
            prims.push(Primitive::AttachPayload {
                center,
                rim_offset_xy: scoop.then_some(h.rim_offset_xy),
            });
        }
        prims.push(Primitive::Audit {
            phase: "carry".into(),
            target: h.label.clone(),
            supports: true,
        });
        self.route_end = WristPose {
            yaw_rad: Some(self.yaw.unwrap_or(s.ee_yaw)),
            tilt_deg: Some(self.tilt.unwrap_or(0.0)),
            tilt_dir_rad: self.tilt_dir,
        };
        if !scoop && a.get("_proposal").is_some() {
            // Regenerate at the measured post-lift pose, not the preview pose.
            let mut req = a["_proposal"].clone();
            if !req.is_object() {
                return Step::fail("InvalidMotion", json!({}));
            }
            req["start"] = json!(ee);
            req["end"] = json!(dst);
            req["hover"] = json!(self.hover_z);
            req["half"] = json!(h.half_extents.unwrap_or([0.04; 3]));
            req["obstacles"] = json!(
                s.clusters
                    .iter()
                    .map(|c| [
                        c.centroid[0],
                        c.centroid[1],
                        c.centroid[2],
                        c.half_extents[0],
                        c.half_extents[1],
                        c.half_extents[2]
                    ])
                    .collect::<Vec<_>>()
            );
            let ranked = crate::proposals::evaluate(req.to_string().as_bytes());
            let Some(routes) = ranked["routes"].as_array() else {
                return Step::fail("InvalidMotion", json!({"reason":ranked["error"]}));
            };
            self.route_ids = routes
                .iter()
                .map(|r| r["id"].as_u64().unwrap() as usize)
                .collect();
            self.routes = routes
                .iter()
                .filter_map(|r| {
                    serde_json::from_value::<Vec<V3>>(r["points"].clone())
                        .ok()
                        .map(|pts| (self.hover_z, pts))
                })
                .collect();
            if self.routes.is_empty() {
                return Step::fail("NoWorkspaceRoute", json!({}));
            }
            prims.push(self.route_check(0));
            self.stage = PlaceStage::Route(0);
        } else if scoop {
            let c = self.center_hover_z;
            let tz = s.table_z;
            let mid_y = 0.5 * (ee[1] + dst[1]);
            let bow_back_x = (self.inp.workspace_min[0] + 0.06).max(ee[0].min(dst[0]) - 0.058);
            self.routes = vec![
                (c, vec![[dst[0], dst[1], c]]),
                (c, vec![[bow_back_x, mid_y, c + 0.008], [dst[0], dst[1], c]]),
                (
                    tz + 0.236,
                    vec![[ee[0], ee[1], tz + 0.236], [dst[0], dst[1], tz + 0.236]],
                ),
                (
                    tz + 0.236,
                    vec![
                        [bow_back_x, mid_y, tz + 0.238],
                        [dst[0], dst[1], tz + 0.236],
                    ],
                ),
            ];
            prims.push(self.route_check(0));
            self.stage = PlaceStage::Route(0);
        } else {
            prims.push(Primitive::PlanTransit {
                xy: [dst[0], dst[1]],
                hover_z: self.hover_z,
                exclude: self.exclude.clone(),
            });
            self.stage = PlaceStage::Transit;
        }
        self.q.act(prims)
    }

    fn route_check(&self, i: usize) -> Primitive {
        let mut wps = vec![self.inp.scene.ee_pos];
        wps.extend(self.routes[i].1.iter().copied());
        Primitive::CheckCarry {
            route_id: self.route_ids.get(i).copied(),
            waypoints: wps,
            end: self.route_end,
            descent: false,
            exclude: self.exclude.clone(),
            n_samples: 9,
            min_clearance_m: 0.012,
        }
    }

    fn carry(&mut self, waypoints: Vec<V3>) -> Step {
        self.hover_z = waypoints.last().map_or(self.hover_z, |w| w[2]);
        self.stage = PlaceStage::Carried;
        let tol = if self.scoop.is_some() { 0.024 } else { 0.012 };
        let p = Primitive::CarryWaypoints {
            waypoints,
            wrist: self.w(),
            exclude: self.exclude.clone(),
            tol_m: tol,
        };
        self.q.act([p])
    }

    fn after_hover(&mut self) -> Step {
        if self.scoop.is_some() {
            self.stage = PlaceStage::Hover;
            return self.q.act([Primitive::HoverClusters]);
        }
        if self.tight_axis().is_some() {
            return self.settle();
        }
        self.descent(ArmReading::default())
    }

    /// Direction of least play when the payload goes into a tight slot (set by `carry`).
    fn tight_axis(&self) -> Option<[f64; 2]> {
        serde_json::from_value(self.inp.args.get("_tight_axis")?.clone()).ok()?
    }

    fn settle(&mut self) -> Step {
        self.fit_tries += 1;
        self.stage = PlaceStage::Settle;
        let lim = MotionLimits {
            tol_m: Some(FIT_SETTLE_TOL_M),
            ..limits(Some(80), None)
        };
        let p = self.move_held([self.dst[0], self.dst[1], self.hover_z], lim, true);
        self.q.act([p])
    }

    /// Hand height with the payload's bottom just below the rim of the slot.
    fn entry_z(&self) -> Option<f64> {
        let rim = arg_f(&self.inp.args, "_rim_z")?;
        Some(rim + self.inp.held.bottom_below_ee_m? - FIT_ENTRY_M).map(|z| z.max(self.dst[2]))
    }

    fn enter(&mut self, z: f64, from_z: f64) -> Step {
        self.stage = PlaceStage::Enter;
        let steps = ((from_z - z) / FIT_ENTRY_STEP_M).ceil() as u32 + 10;
        let p = self.move_held(
            [self.dst[0], self.dst[1], z],
            MotionLimits {
                tol_m: Some(FIT_SETTLE_TOL_M),
                ..limits(Some(steps), None)
            },
            true,
        );
        self.q.act([p])
    }

    /// The hand was pushed aside on its way down: the payload rests on a wall, not in the slot. A wall
    /// pushes the hand away from itself, so the next try starts a step further in that direction.
    fn off_the_wall(&mut self, a: ArmReading) -> Option<Step> {
        let u = self.tight_axis()?;
        let side = [a.ee_pos[0] - self.dst[0], a.ee_pos[1] - self.dst[1]];
        if norm2(side) <= FIT_DEFLECT_M {
            return None;
        }
        if self.fit_tries >= FIT_MAX_TRIES {
            let ee = a.ee_pos.map(round4);
            return Some(Step::fail("InsertionBlocked", json!({ "ee_pos": ee })));
        }
        let step = FIT_SHIFT_M.copysign(side[0] * u[0] + side[1] * u[1]);
        self.dst = [
            self.dst[0] + step * u[0],
            self.dst[1] + step * u[1],
            self.dst[2],
        ];
        Some(self.settle())
    }

    fn descent(&mut self, a: ArmReading) -> Step {
        let scoop = self.scoop.is_some();
        self.target_z =
            (self.inp.scene.table_z + if scoop { 0.038 } else { 0.025 }).max(self.dst[2]);
        if !scoop {
            return self.touchdown();
        }
        let end = WristPose {
            yaw_rad: Some(self.yaw.unwrap_or(a.ee_yaw)),
            tilt_deg: Some(self.tilt.unwrap_or(0.0)),
            tilt_dir_rad: self.tilt_dir,
        };
        self.stage = PlaceStage::Descent;
        let p = Primitive::CheckCarry {
            route_id: None,
            waypoints: vec![a.ee_pos, [self.dst[0], self.dst[1], self.target_z]],
            end,
            descent: true,
            exclude: self.exclude.clone(),
            n_samples: 7,
            min_clearance_m: 0.006,
        };
        self.q.act([p])
    }

    fn touchdown(&mut self) -> Step {
        let scoop = self.scoop.is_some();
        let gentle = scoop || truthy(self.inp.args.get("gentle_touchdown"));
        let lim = MotionLimits {
            max_steps: Some(115),
            tol_m: Some(0.012),
            min_steps_before_stall: Some(if scoop { 75 } else { 0 }),
            max_step_speed: gentle.then_some(0.28),
            check_slip: None,
        };
        let held = self.inp.held.label.clone();
        self.stage = PlaceStage::Touch;
        let touch = self.move_held([self.dst[0], self.dst[1], self.target_z], lim, true);
        self.q.act([
            Primitive::Audit {
                phase: "touchdown".into(),
                target: held,
                supports: true,
            },
            touch,
        ])
    }

    fn spiral(&mut self, k: usize) -> Step {
        let off = spiral_offsets()[k];
        self.stage = PlaceStage::Spiral(k);
        let xyz = [self.dst[0] + off[0], self.dst[1] + off[1], self.target_z];
        self.q
            .act([mv(xyz, self.yaw, None, true, limits(Some(22), None))])
    }

    fn release_point(&self, ee: V3) -> V3 {
        let r = self.inp.held.rim_offset_xy;
        [ee[0] - r[0], ee[1] - r[1], ee[2]]
    }

    fn release(&mut self, a: ArmReading) -> Step {
        self.release_xyz = self.release_point(a.ee_pos);
        self.held_at_release = a.jaw_width_m > GRIP_EMPTY_WIDTH_M;
        self.open_jaws(false, false)
    }

    fn open_jaws(&mut self, directional: bool, retry: bool) -> Step {
        self.stage = PlaceStage::Opening { directional, retry };
        let steps = if retry {
            8
        } else if !directional && (self.inp.held.rolling || self.scoop.is_some()) {
            18
        } else {
            14
        };
        self.q.act([grip(false, steps)])
    }

    fn retract(&mut self, a: ArmReading) -> Step {
        let h = self.inp.held.clone();
        let scoop = self.scoop;
        let ee = a.ee_pos;
        let mut retract_xy = [self.dst[0], self.dst[1]];
        let mut prims = vec![Primitive::Audit {
            phase: "retract".into(),
            target: h.label.clone(),
            supports: true,
        }];
        if let Some(sc) = scoop {
            let out = [sc[3], sc[4]];
            let clear = [
                ee[0] + out[0] * 0.032,
                ee[1] + out[1] * 0.032,
                ee[2] + 0.038,
            ];
            retract_xy = [ee[0] + out[0] * 0.050, ee[1] + out[1] * 0.050];
            let lim = MotionLimits {
                max_steps: Some(65),
                max_step_speed: Some(0.36),
                ..Default::default()
            };
            prims.push(self.move_held(clear, lim, true));
        }
        prims.extend([
            Primitive::MarkSettled {
                label: h.label,
                release_xyz: self.release_xyz,
            },
            Primitive::ClearHeld,
            mv(
                [retract_xy[0], retract_xy[1], self.hover_z],
                None,
                None,
                true,
                limits(Some(65), Some(35)),
            ),
            Primitive::Idle,
            home(&self.inp.scene, true),
            grip(false, 6),
            Primitive::RecordFrame,
        ]);
        self.stage = PlaceStage::Finish;
        self.q.act(prims)
    }

    fn directional_start(&mut self) -> Step {
        let Some(ad) = unit_json(self.inp.args.get("approach_dir")) else {
            return Step::fail("InvalidTarget", json!({}));
        };
        self.ad = ad;
        self.floor_z = self.dst[2];
        let retract = arg_f(&self.inp.args, "retract_m").unwrap_or(0.18);
        // Travel high enough that the payload's bottom clears the highest surface it will sweep over
        // (e.g. a microwave's entry lip), then lower onto the support only once inside.
        if let Some(he) = self.inp.held.half_extents {
            let len = (ad[0] * ad[0] + ad[1] * ad[1]).sqrt();
            if len >= 1e-6 {
                let horiz = [ad[0] / len, ad[1] / len, 0.0 / len];
                let start = sub(self.dst, scale(ad, retract));
                let d = sub(self.dst, start);
                let span = d[0] * horiz[0] + d[1] * horiz[1] + d[2] * horiz[2];
                self.stage = PlaceStage::DirCorridor;
                return self.q.act([Primitive::CorridorTopZ {
                    start,
                    horiz,
                    span_m: span,
                    radius_m: he[0].max(he[1]),
                    z_max: self.dst[2],
                }]);
            }
        }
        self.directional_approach(None)
    }

    fn directional_approach(&mut self, lip_z: Option<f64>) -> Step {
        if let (Some(lip), Some(bottom)) = (lip_z, self.inp.held.bottom_below_ee_m) {
            self.dst[2] = self.floor_z.max(lip + bottom + SEAT_CLEARANCE_M);
        }
        let retract = arg_f(&self.inp.args, "retract_m").unwrap_or(0.18);
        self.entry = sub(self.dst, scale(self.ad, retract));
        let e = self.entry;
        self.high_entry = [e[0], e[1], (e[2] + 0.14).max(self.inp.scene.table_z + 0.26)];
        self.stage = PlaceStage::DirHigh;
        let p = self.move_held(self.high_entry, MotionLimits::default(), false);
        self.q.act([p])
    }

    fn directional_release(&mut self, a: ArmReading) -> Step {
        self.release_xyz = self.release_point(a.ee_pos);
        self.held_at_release = a.jaw_width_m > GRIP_EMPTY_WIDTH_M;
        self.open_jaws(true, false)
    }

    fn directional_retract(&mut self) -> Step {
        self.stage = PlaceStage::Finish;
        let prims = [
            Primitive::ClearHeld,
            mv(self.entry, None, None, true, limits(Some(80), Some(35))),
            mv(
                self.high_entry,
                None,
                None,
                true,
                limits(Some(65), Some(35)),
            ),
            home(&self.inp.scene, true),
            grip(false, 6),
            Primitive::RecordFrame,
        ];
        self.q.act(prims)
    }
}

impl SkillProgram for Place {
    fn next(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(p) = self.q.0.pop_front() {
            return Step::act(p);
        }
        let stage = self.stage;
        self.stage = PlaceStage::Finished;
        let a = arm(o);
        let result = o.map(|o| &o.result);
        match stage {
            PlaceStage::Start => self.start(),
            PlaceStage::Route(i) => {
                let Some(PrimitiveResult::PathCheck { ok, detail }) = result else {
                    return protocol_error("route");
                };
                if *ok {
                    let wps = self.routes[i].1.clone();
                    return self.carry(wps);
                }
                if i + 1 < self.routes.len() {
                    self.stage = PlaceStage::Route(i + 1);
                    let p = self.route_check(i + 1);
                    return self.q.act([p]);
                }
                Step::Fail {
                    fault: collision_fault(detail),
                    report: Value::Null,
                }
            }
            PlaceStage::Transit => {
                let Some(PrimitiveResult::Transit {
                    waypoints,
                    min_clearance_m,
                    worst_link,
                }) = result
                else {
                    return protocol_error("transit");
                };
                let Some(mut wps) = waypoints.clone() else {
                    return Step::fail(
                        "SweptCollision",
                        json!({ "link": worst_link, "clearance_m": round4(*min_clearance_m) }),
                    );
                };
                let ee = self.inp.scene.ee_pos;
                if let Some(first_z) = wps.first().map(|w| w[2]) {
                    if ee[2] < first_z - 0.04 {
                        wps.insert(0, [ee[0], ee[1], first_z]);
                    }
                }
                self.carry(wps)
            }
            PlaceStage::Carried => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("carried");
                };
                if a.slip {
                    return self.slip_fault();
                }
                let scoop = self.scoop.is_some();
                if !reached && !(scoop && stalled) {
                    return motion_fault(stalled);
                }
                if scoop && self.hover_z > self.center_hover_z + 0.02 {
                    self.hover_z = self.center_hover_z;
                    let lim = MotionLimits {
                        max_steps: Some(65),
                        tol_m: Some(0.020),
                        max_step_speed: Some(0.30),
                        check_slip: Some(true),
                        ..Default::default()
                    };
                    self.stage = PlaceStage::Rehover;
                    let p = self.move_held([self.dst[0], self.dst[1], self.hover_z], lim, true);
                    return self.q.act([p]);
                }
                self.after_hover()
            }
            PlaceStage::Rehover => {
                if a.slip {
                    return self.slip_fault();
                }
                self.after_hover()
            }
            PlaceStage::Hover => {
                let Some(PrimitiveResult::Clusters { clusters }) = result else {
                    return protocol_error("hover");
                };
                let r = self.inp.held.rim_offset_xy;
                let target = [self.dst[0] - r[0], self.dst[1] - r[1]];
                let corr =
                    plate_hover_correction(clusters, a.ee_pos, target, self.inp.scene.table_z);
                if norm2(corr) >= 0.004 {
                    self.dst[0] += corr[0];
                    self.dst[1] += corr[1];
                    let lim = MotionLimits {
                        max_steps: Some(50),
                        tol_m: Some(0.018),
                        min_steps_before_stall: Some(35),
                        max_step_speed: Some(0.25),
                        check_slip: Some(true),
                    };
                    self.stage = PlaceStage::Recentre;
                    let p = self.move_held([self.dst[0], self.dst[1], self.hover_z], lim, true);
                    return self.q.act([p]);
                }
                self.descent(a)
            }
            PlaceStage::Recentre => {
                if a.slip {
                    return self.slip_fault();
                }
                self.descent(a)
            }
            PlaceStage::Settle => {
                if a.slip {
                    return self.slip_fault();
                }
                match self.entry_z() {
                    Some(z) if z < a.ee_pos[2] => self.enter(z, a.ee_pos[2]),
                    _ => self.descent(a),
                }
            }
            PlaceStage::Enter => self.off_the_wall(a).unwrap_or_else(|| self.descent(a)),
            PlaceStage::Descent => {
                let Some(PrimitiveResult::PathCheck { ok, detail }) = result else {
                    return protocol_error("descent");
                };
                if !ok {
                    return Step::Fail {
                        fault: collision_fault(detail),
                        report: Value::Null,
                    };
                }
                self.touchdown()
            }
            PlaceStage::Touch => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("touch");
                };
                if stalled
                    && !reached
                    && truthy(self.inp.args.get("spiral_search"))
                    && a.ee_pos[2] > self.target_z + 0.015
                {
                    return self.spiral(0);
                }
                self.before_release(a)
            }
            PlaceStage::Spiral(k) => {
                let Some((reached, _)) = motion(o) else {
                    return protocol_error("spiral");
                };
                if !reached && a.ee_pos[2] > self.target_z + 0.012 && k + 1 < spiral_offsets().len()
                {
                    return self.spiral(k + 1);
                }
                self.before_release(a)
            }
            PlaceStage::Opening { directional, retry } => {
                if !feedback::opened(a.jaw_width_m, self.inp.scene.gripper_max_width_m) {
                    if retry {
                        return Step::fail(
                            "ReleaseObstructed",
                            json!({"jaw_width_m":a.jaw_width_m}),
                        );
                    }
                    return self.open_jaws(directional, true);
                }
                if directional {
                    self.directional_retract()
                } else {
                    self.retract(a)
                }
            }
            PlaceStage::RollGrip => self.release(a),
            PlaceStage::DirCorridor => {
                let lip = match result {
                    Some(PrimitiveResult::Measured { value }) => *value,
                    _ => None,
                };
                self.directional_approach(lip)
            }
            PlaceStage::DirHigh => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("dir_high");
                };
                if !reached {
                    return motion_fault(stalled);
                }
                self.stage = PlaceStage::DirEntry;
                let p = self.move_held(self.entry, MotionLimits::default(), true);
                self.q.act([p])
            }
            PlaceStage::DirEntry => {
                let Some((reached, stalled)) = motion(o) else {
                    return protocol_error("dir_entry");
                };
                if !(reached || stalled) {
                    return Step::fail("UnreachablePose", json!({}));
                }
                self.stage = PlaceStage::DirSeat;
                let p = self.move_held(self.dst, limits(Some(90), None), true);
                self.q.act([p])
            }
            PlaceStage::DirSeat => {
                if self.dst[2] > self.floor_z {
                    self.stage = PlaceStage::DirLower;
                    let lim = MotionLimits {
                        max_steps: Some(60),
                        max_step_speed: Some(0.28),
                        ..Default::default()
                    };
                    let p = self.move_held([a.ee_pos[0], a.ee_pos[1], self.floor_z], lim, true);
                    return self.q.act([p]);
                }
                self.directional_release(a)
            }
            PlaceStage::DirLower => self.directional_release(a),
            PlaceStage::Finish => {
                let rel = self.release_xyz.map(round4);
                done(json!({
                    "ok": true, "release_xyz": rel, "held_at_release": self.held_at_release,
                    "success": null, "steps": null
                }))
            }
            PlaceStage::Finished => protocol_error("finished"),
        }
    }
}

impl Place {
    /// A rolling payload is re-squeezed briefly so it does not roll off as the jaw opens.
    fn before_release(&mut self, a: ArmReading) -> Step {
        if self.inp.held.rolling {
            self.stage = PlaceStage::RollGrip;
            return self.q.act([grip(true, 6)]);
        }
        self.release(a)
    }
}

// ---------------------------------------------------------------------------------------------
// carry / insert
// ---------------------------------------------------------------------------------------------

/// Half-length of an oriented box's footprint along the horizontal unit direction `dir`.
fn extent_along(he: V3, quat_wxyz: Option<[f64; 4]>, dir: [f64; 2]) -> f64 {
    let q = quat_wxyz.unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let yaw = 2.0 * q[3].atan2(q[0]);
    let (c, s) = (yaw.cos(), yaw.sin());
    (dir[0] * c + dir[1] * s).abs() * he[0] + (-dir[0] * s + dir[1] * c).abs() * he[1]
}

/// A tracked object as carry sees it at start.
#[derive(Debug, Clone, Deserialize)]
pub struct CarryTag {
    pub pos_world: Option<[f64; 3]>,
    pub half_extents: Option<[f64; 3]>,
    pub quat_world: Option<[f64; 4]>,
    #[serde(default)]
    pub is_container: bool,
    #[serde(default)]
    pub region_anchor: bool,
    #[serde(default)]
    pub is_thin_plate: bool,
    #[serde(default)]
    pub is_hollow_open: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CarryInput {
    /// `carry` or `insert`.
    pub name: String,
    pub scene: PickScene,
    pub tags: HashMap<String, CarryTag>,
    pub held_label: Option<String>,
    pub held_bottom_below_ee_m: Option<f64>,
    /// Main camera's horizontal `(right, front)` unit vectors.
    pub camera_axes_xy: [[f64; 2]; 2],
    #[serde(default)]
    pub args: Value,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CarryStage {
    Start,
    Edge,
    Floor,
    Opening,
    Picked,
    Resume,
    Placed,
    SlipRecover,
    SlipRetry,
    ReadSrc,
    Observed,
    Verify(Option<[[f64; 3]; 2]>),
    Output,
    Finished,
}

/// A payload turned to go between close walls.
#[derive(Debug, Clone, Copy)]
struct TightFit {
    yaw_rad: f64,
    /// Lowest hand height: the fingers open across the slot, so they stay above its walls.
    hand_z: f64,
    tight_axis: [f64; 2],
    rim_z: f64,
}

pub struct Carry {
    inp: CarryInput,
    stage: CarryStage,
    q: Queue,
    src: Option<String>,
    dst: Option<String>,
    src_he: V3,
    src_is_plate: bool,
    relation: String,
    /// Wrist yaw for a placement beside an anchor: the hand's long (grip) axis along the anchor's edge.
    relation_yaw: Option<f64>,
    gentle: bool,
    dst_xyz: V3,
    floor_z: Option<f64>,
    fitted: Option<TightFit>,
    refreshed: bool,
    arrival: Option<Arrival>,
    retry: i64,
    max_retries: i64,
    res: Value,
}

fn placement_visible(s: &TagView, d: &TagView) -> bool {
    [s, d]
        .iter()
        .all(|t| t.visibility.as_deref() == Some("Visible"))
}

/// `s` rests on `d`: its centre is over `d`'s footprint and its box bottom lies within `d`'s vertical
/// extent, widened by `s`'s own half-height (a partial view can halve a measured height, so the bottom
/// read from the box is uncertain by that much).
fn on_support(s: &TagView, d: &TagView) -> bool {
    let bottom = s.pos_world[2] - s.half_extents[2];
    let dz = bottom - d.pos_world[2];
    let delta = [
        s.pos_world[0] - d.pos_world[0],
        s.pos_world[1] - d.pos_world[1],
    ];
    norm2(delta) <= d.half_extents[0].max(d.half_extents[1])
        && dz.abs() <= d.half_extents[2] + s.half_extents[2]
}

fn label_arg(args: &Value, a: &str, b: &str) -> Option<String> {
    [a, b].iter().find_map(|k| match args.get(*k) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) if n.as_f64() != Some(0.0) => Some(n.to_string()),
        _ => None,
    })
}

fn int_arg(args: &Value, key: &str, default: i64) -> i64 {
    args.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |x| x as i64)
}

impl Carry {
    pub fn new(inp: CarryInput) -> Self {
        Self {
            inp,
            stage: CarryStage::Start,
            q: Queue::default(),
            src: None,
            dst: None,
            src_he: [0.02; 3],
            src_is_plate: false,
            relation: String::new(),
            relation_yaw: None,
            gentle: false,
            dst_xyz: [0.0; 3],
            floor_z: None,
            fitted: None,
            refreshed: false,
            arrival: None,
            retry: 0,
            max_retries: 2,
            res: Value::Null,
        }
    }

    /// Offset the drop XY inside/on `dst` away from items already resting there.
    fn deconflicted_xy(&self, dp: V3, dhe: V3, d: &CarryTag) -> [f64; 2] {
        let (d_rx, d_ry) = (dhe[0], dhe[1]);
        let mut occupants: Vec<(f64, f64, f64)> = Vec::new();
        for (lbl, m) in &self.inp.tags {
            if Some(lbl) == self.src.as_ref() || Some(lbl) == self.dst.as_ref() {
                continue;
            }
            if m.is_container || m.region_anchor || Some(lbl) == self.inp.held_label.as_ref() {
                continue;
            }
            let (Some(op), Some(ohe)) = (m.pos_world, m.half_extents) else {
                continue;
            };
            if (op[0] - dp[0]).abs() <= d_rx + 0.035
                && (op[1] - dp[1]).abs() <= d_ry + 0.035
                && op[2] >= dp[2] - dhe[2] - 0.03
            {
                occupants.push((op[0], op[1], 0.025f64.max(ohe[0].max(ohe[1]))));
            }
        }
        if occupants.is_empty() {
            return [dp[0], dp[1]];
        }
        let hollow = d.is_hollow_open || (d.is_container && dhe[2] >= 0.038);
        let s_rad = 0.018f64.max(0.55 * self.src_he[0].min(self.src_he[1]));
        let (max_rx, max_ry) = if d.is_thin_plate {
            (
                0.035f64.min(0.012f64.max(0.30 * d_rx)),
                0.035f64.min(0.012f64.max(0.30 * d_ry)),
            )
        } else if hollow {
            (0.015f64.max(d_rx - s_rad), 0.015f64.max(d_ry - s_rad))
        } else {
            (0.025f64.max(0.65 * d_rx), 0.025f64.max(0.65 * d_ry))
        };
        let (mut best, mut best_score) = ([dp[0], dp[1]], -1e9);
        let ks = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for kx in ks {
            for ky in ks {
                let (cx, cy) = (dp[0] + kx * max_rx, dp[1] + ky * max_ry);
                let min_clear = occupants
                    .iter()
                    .map(|(ox, oy, r)| (cx - ox).hypot(cy - oy) - r)
                    .fold(f64::INFINITY, f64::min);
                let sc = min_clear - 0.15 * f64::hypot(kx, ky);
                if sc > best_score {
                    (best_score, best) = (sc, [cx, cy]);
                }
            }
        }
        best
    }

    /// Horizontal unit direction of the requested relation (camera-relative left/right/front/behind).
    fn relation_dir(&self) -> Option<[f64; 2]> {
        let [right, front] = self.inp.camera_axes_xy;
        match self
            .relation
            .trim()
            .to_lowercase()
            .replace(' ', "_")
            .as_str()
        {
            "right_of" | "right" => Some(right),
            "left_of" | "left" => Some([-right[0], -right[1]]),
            "in_front_of" | "front" => Some(front),
            "behind" | "back" => Some([-front[0], -front[1]]),
            _ => None,
        }
    }

    /// Probe the anchor's real edge on the placement side: march from just outside its (circumscribing)
    /// box back toward its centre through its upper body, so round or irregular anchors are not treated
    /// as their box. Probing the upper half keeps the table surface out of the probe tube.
    fn edge_probe(&self, dp: V3, dhe: V3, quat: Option<[f64; 4]>, dir: [f64; 2]) -> Primitive {
        let box_ext = extent_along(dhe, quat, dir);
        Primitive::FaceOffset {
            anchor: [dp[0], dp[1], dp[2] + 0.5 * dhe[2]],
            dir: [-dir[0], -dir[1], 0.0],
            lead_in_m: box_ext + EDGE_PROBE_MARGIN_M,
            reach_m: 0.0,
        }
    }

    /// Drop point and wrist yaw for "beside the anchor" given the anchor's extent along `dir`. The fingers
    /// close along the wrist yaw and the hand body is long along that axis, so the yaw is set across `dir`:
    /// the hand lies along the anchor's edge instead of overhanging it (a tall object on the anchor would
    /// block it) and the jaws open sideways. The held object's long side then faces the anchor (pick grips
    /// across the short side), so the footprints touch at anchor extent + its half-length + release clearance.
    fn beside(&self, dp: V3, anchor_ext: f64, dir: [f64; 2]) -> (V3, f64) {
        let he = self.src_he;
        let default_dist = anchor_ext + he[0].max(he[1]) + SEAT_CLEARANCE_M;
        let dist = arg_f(&self.inp.args, "offset_m").unwrap_or(default_dist);
        let tz = self.inp.scene.table_z;
        let drop_z = (tz + he[2] + 0.008).max(tz + 0.025);
        let yaw = yaw_near_home(
            dir[1].atan2(dir[0]) + 0.5 * std::f64::consts::PI,
            self.inp.scene.home_yaw,
        );
        ([dp[0] + dir[0] * dist, dp[1] + dir[1] * dist, drop_z], yaw)
    }

    fn start(&mut self) -> Step {
        let a = self.inp.args.clone();
        self.src = label_arg(&a, "label", "source_label");
        self.dst = label_arg(&a, "target_label", "receptacle_label");
        if let Some(src) = &self.src {
            if !self.inp.tags.contains_key(src) && a.get("start_xyz").is_none_or(Value::is_null) {
                return Step::fail("TrackingLost", json!({}));
            }
        }
        let src_obj = self
            .src
            .as_ref()
            .and_then(|s| self.inp.tags.get(s))
            .cloned();
        if let Some(o) = &src_obj {
            self.src_he = o.half_extents.unwrap_or([0.02; 3]);
            self.src_is_plate = o.is_thin_plate;
        }
        let src_rolling = src_obj.is_some() && is_rolling_spheroid(self.src_he);
        self.relation = a
            .get("relation")
            .filter(|v| !v.is_null())
            .map_or(String::new(), |v| {
                v.as_str()
                    .map_or_else(|| v.to_string(), str::to_string)
                    .trim()
                    .to_string()
            });
        if a.get("_resume") == Some(&Value::Bool(true)) {
            if self.src.is_none()
                || self.src != self.inp.held_label
                || self.dst == self.src
                || !self
                    .dst
                    .as_ref()
                    .is_some_and(|d| self.inp.tags.contains_key(d))
                || self.src_is_plate
                || !self.relation.is_empty()
            {
                return Step::fail("InvalidHeldTransfer", json!({}));
            }
            self.max_retries = 0;
        } else {
            self.max_retries = int_arg(&a, "max_retries", 2);
        }
        self.retry = int_arg(&a, "_carry_retry", 0);
        let dst_obj = self
            .dst
            .as_ref()
            .and_then(|d| self.inp.tags.get(d))
            .cloned();
        if let Some(d) = dst_obj {
            let (Some(dp), Some(dhe)) = (d.pos_world, d.half_extents) else {
                return Step::fail("InvalidTarget", json!({}));
            };
            if !self.relation.is_empty() {
                let Some(dir) = self.relation_dir() else {
                    return Step::fail("InvalidTarget", json!({ "relation": self.relation }));
                };
                self.stage = CarryStage::Edge;
                return self.q.act([self.edge_probe(dp, dhe, d.quat_world, dir)]);
            }
            let [mut tx, mut ty] = self.deconflicted_xy(dp, dhe, &d);
            if (tx, ty) == (dp[0], dp[1])
                && dhe[2] >= 0.035
                && (d.is_container || dhe[0].min(dhe[1]) > 0.055)
            {
                if let Some(cam) = self.inp.scene.camera_xyz {
                    let v = [dp[0] - cam[0], dp[1] - cam[1]];
                    let n = norm2(v);
                    if v.iter().all(|x| x.is_finite()) && n > 1e-6 {
                        let step = 0.015f64.min(0.18 * dhe[0].min(dhe[1]));
                        tx += v[0] / n * step;
                        ty += v[1] / n * step;
                    }
                }
            }
            let he = self.src_he;
            let flat_small_or_tall = (!d.is_thin_plate && dhe[2] < 0.038)
                || (dhe[0] < 0.085 && dhe[1] < 0.085 && he[2] >= 0.030);
            let drop_z = if self.src_is_plate {
                (self.inp.scene.table_z + 0.038).max(dp[2] + 0.025)
            } else if src_rolling {
                dp[2] + he[2] + 0.006
            } else if flat_small_or_tall {
                self.gentle = true;
                dp[2] + dhe[2] + 0.012f64.max(0.022f64.min(he[2] * 0.40))
            } else {
                dp[2]
                    + dhe[2]
                    + if self.inp.name == "insert" || d.is_container {
                        0.045
                    } else {
                        0.030
                    }
            };
            self.dst_xyz = [tx, ty, drop_z];
            if d.is_container && !self.src_is_plate && !src_rolling {
                let q = d.quat_world.unwrap_or([1.0, 0.0, 0.0, 0.0]);
                self.stage = CarryStage::Floor;
                return self.q.act([Primitive::ReceptacleFloor {
                    center: dp,
                    half_extents: dhe,
                    yaw_rad: 2.0 * q[3].atan2(q[0]),
                }]);
            }
            return self.pick();
        }
        let Some(t) = arg_xyz(&a, "target_xyz") else {
            return Step::fail("InvalidTarget", json!({}));
        };
        self.dst_xyz = t;
        self.gentle = true;
        self.pick()
    }

    /// Aim between the walls, turning the payload when it does not fit as it would be held.
    fn fit_to(&mut self, open: Opening) {
        let Some((foot, grasp_yaw)) = self.held_footprint() else {
            return;
        };
        let want = [self.dst_xyz[0], self.dst_xyz[1]];
        let Some(fit) = open.fit(foot, want) else {
            return;
        };
        let Fit {
            xy,
            turn_rad,
            tight_axis,
        } = fit;
        (self.dst_xyz[0], self.dst_xyz[1]) = (xy[0], xy[1]);
        let top = self
            .dst
            .as_ref()
            .and_then(|d| self.inp.tags.get(d))
            .and_then(|d| d.pos_world.zip(d.half_extents))
            .map(|(p, he)| p[2] + he[2]);
        if let (true, Some(top)) = (turn_rad != 0.0, top) {
            self.fitted = Some(TightFit {
                yaw_rad: wrap_angle(grasp_yaw + turn_rad),
                hand_z: top + self.inp.scene.fingertip_reach_m + SEAT_CLEARANCE_M,
                tight_axis,
                rim_z: top,
            });
        }
    }

    /// Footprint of a flat payload as gripped across its thin side, and the wrist yaw of that grip.
    fn held_footprint(&self) -> Option<(Footprint, f64)> {
        let a = &self.inp.args;
        let src = self.inp.tags.get(self.src.as_ref()?)?;
        let (he, [qw, _, _, qz]) = (src.half_extents?, src.quat_world?);
        let custom = ["pick_yaw_rad", "yaw_rad"]
            .iter()
            .any(|k| a.get(*k).is_some_and(Value::is_number));
        let other_grip = [
            "grasp_mode",
            "rim_dir_xy",
            "place_yaw_rad",
            "approach_dir",
            "_resume",
        ]
        .iter()
        .any(|k| a.get(*k).is_some_and(|v| !v.is_null()));
        if custom || other_grip || he[0].min(he[1]) > FIT_MAX_HALF_THICKNESS_M {
            return None;
        }
        let turned = if he[1] > he[0] {
            0.5 * std::f64::consts::PI
        } else {
            0.0
        };
        let yaw_rad = 2.0 * qz.atan2(qw) + turned;
        let half_extents_xy = [he[0].max(he[1]), he[0].min(he[1])];
        let grasp = yaw_near_home(
            yaw_rad + 0.5 * std::f64::consts::PI,
            self.inp.scene.home_yaw,
        );
        Some((
            Footprint {
                half_extents_xy,
                yaw_rad,
            },
            grasp,
        ))
    }

    fn pick(&mut self) -> Step {
        let a = &self.inp.args;
        let key_or = |k: &str, alt: Value| a.get(k).cloned().unwrap_or(alt);
        let mut pick = json!({
            "yaw_rad": key_or("pick_yaw_rad", a.get("yaw_rad").cloned().unwrap_or(Value::Null)),
            "grasp_z_offset": key_or("grasp_z_offset", json!(0.0)),
            "max_retries": self.max_retries,
        });
        for k in [
            "_contact_point",
            "grasp_mode",
            "rim_dir_xy",
            "scoop_out_xy",
            "auto_select_clear_azimuth",
            "tilt_deg",
            "tilt_dir_rad",
            "start_xyz",
            "depth_comp_m",
            "half_extents",
            "allow_auto_clear",
            "wrist_servo",
        ] {
            if let Some(v) = a.get(k).filter(|v| !v.is_null()) {
                pick[k] = v.clone();
            }
        }
        if let Some(src) = &self.src {
            pick["label"] = json!(src);
        }
        // A full carry retry must not restart the same rim pinch.
        if self.retry > 0 && pick["grasp_mode"] == "rim" {
            pick["_pick_retry"] = json!(self.retry);
        }
        if self.src_is_plate {
            pick["_place_target_xyz"] = json!(self.dst_xyz);
            pick["_place_exclude_labels"] = json!(self.dst.iter().collect::<Vec<_>>());
        }
        let supports = match (&self.dst, self.relation.is_empty()) {
            (Some(d), true) => vec![d.clone()],
            _ => vec![],
        };
        if a.get("_resume") == Some(&Value::Bool(true)) {
            self.stage = CarryStage::Resume;
            return Step::act(Primitive::SetSupports { labels: supports });
        }
        self.stage = CarryStage::Picked;
        self.q.act([
            Primitive::SetSupports { labels: supports },
            Primitive::RunSkill {
                name: "pick".into(),
                args: pick,
            },
        ])
    }

    fn reobserve_release(&mut self, detail: Value) -> Step {
        let (Some(src), Some(dst)) = (self.src.clone(), self.dst.clone()) else {
            return protocol_error("missing_tracks");
        };
        if self.refreshed {
            return Step::fail("PlacementUnverified", detail);
        }
        // A single dropout invalidates both samples. Never repeat the release.
        self.refreshed = true;
        self.stage = CarryStage::Verify(None);
        self.q.act([
            grip(false, 3),
            Primitive::ObserveWorld,
            Primitive::ReadTags {
                labels: vec![src, dst],
            },
        ])
    }

    fn transfer(&mut self, bottom_m: Option<f64>) -> Step {
        if let (Some(floor), Some(bottom)) = (self.floor_z, bottom_m) {
            // Seat the payload on the measured floor instead of dropping it from the rim.
            let mut seat_z = floor + bottom + SEAT_CLEARANCE_M;
            // A partial depth slice of the payload can make a thin plate read deep. However deep it
            // reads, the fingertips stay above its lip by the lip's measurement uncertainty (one
            // depth sample there).
            let lip = self
                .dst
                .as_ref()
                .and_then(|d| self.inp.tags.get(d))
                .filter(|d| d.is_thin_plate)
                .and_then(|d| d.pos_world.zip(d.half_extents))
                .map(|(p, he)| [p[0], p[1], p[2] + he[2]]);
            if let Some(lip) = lip {
                let sc = &self.inp.scene;
                seat_z = seat_z.max(lip[2] + sc.fingertip_reach_m + sc.depth_sample_m(lip));
            }
            self.dst_xyz[2] = self.dst_xyz[2].min(seat_z);
            self.gentle = true;
        }
        if let Some(fit) = self.fitted {
            self.dst_xyz[2] = self.dst_xyz[2].min(fit.hand_z);
            self.gentle = true;
        }
        let a = &self.inp.args;
        let spiral = match a.get("spiral_search") {
            Some(v) => truthy(Some(v)),
            None => self.inp.name == "insert",
        };
        let mut place = json!({
            "xyz": self.dst_xyz,
            "yaw_rad": a
                .get("place_yaw_rad")
                .or_else(|| a.get("yaw_rad"))
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or_else(|| json!(self.fitted.map(|f| f.yaw_rad).or(self.relation_yaw))),
            "spiral_search": spiral,
            "gentle_touchdown": self.gentle,
            "_tight_axis": self.fitted.map(|f| f.tight_axis),
            "_rim_z": self.fitted.map(|f| f.rim_z),
        });
        for k in [
            "approach_dir",
            "retract_m",
            "tilt_deg",
            "tilt_dir_rad",
            "_proposal",
        ] {
            if let Some(v) = a.get(k).filter(|v| !v.is_null()) {
                place[k] = v.clone();
            }
        }
        self.stage = CarryStage::Placed;
        self.q.act([Primitive::RunSkill {
            name: "place".into(),
            args: place,
        }])
    }

    fn retry_carry(&mut self) -> Step {
        let mut args = self.inp.args.clone();
        args["_carry_retry"] = json!(self.retry + 1);
        self.stage = CarryStage::Output;
        // The original skill always retries as `carry` (an insert keeps `spiral_search` via its args only).
        self.q.act([Primitive::RunSkill {
            name: "carry".into(),
            args,
        }])
    }
}

impl SkillProgram for Carry {
    fn next(&mut self, o: Option<&Outcome>) -> Step {
        if let Some(p) = self.q.0.pop_front() {
            return Step::act(p);
        }
        let stage = self.stage;
        self.stage = CarryStage::Finished;
        let result = o.map(|o| &o.result);
        match stage {
            CarryStage::Start => self.start(),
            CarryStage::Edge => {
                let d = self
                    .dst
                    .as_ref()
                    .and_then(|d| self.inp.tags.get(d))
                    .cloned();
                let (Some(d), Some(dir)) = (d, self.relation_dir()) else {
                    return protocol_error("carry edge");
                };
                let (Some(dp), Some(dhe)) = (d.pos_world, d.half_extents) else {
                    return protocol_error("carry edge");
                };
                let box_ext = extent_along(dhe, d.quat_world, dir);
                // Probe offset is along -dir from the anchor, starting `box_ext + margin` out: the edge is at
                // `-offset` along dir. Trust it only inside the box (anything else is another object or noise).
                let measured = match result {
                    Some(PrimitiveResult::Measured { value: Some(off) }) => {
                        Some(-off).filter(|e| *e > 0.0 && *e <= box_ext)
                    }
                    _ => None,
                };
                let (xyz, yaw) = self.beside(dp, measured.unwrap_or(box_ext), dir);
                self.dst_xyz = xyz;
                self.relation_yaw = Some(yaw);
                self.gentle = true;
                self.pick()
            }
            CarryStage::Floor => {
                let d = self.dst.as_ref().and_then(|d| self.inp.tags.get(d));
                let Some((dp, dhe)) = d.and_then(|d| d.pos_world.zip(d.half_extents)) else {
                    return self.pick();
                };
                if let Some(PrimitiveResult::Measured { value: Some(floor) }) = result {
                    // Only deep receptacles (walls taller than the payload) need seating; on shallow ones
                    // the rim release is already a short drop and lowering further risks the hand on the rim.
                    if (dp[2] + dhe[2]) - floor > 2.0 * self.src_he[2] {
                        self.floor_z = Some(*floor);
                    }
                }
                self.stage = CarryStage::Opening;
                self.q.act([Primitive::ReceptacleOpening {
                    center: dp,
                    half_extents: dhe,
                }])
            }
            CarryStage::Opening => {
                if let Some(PrimitiveResult::Opening { value: Some(open) }) = result {
                    self.fit_to(*open);
                }
                self.pick()
            }
            CarryStage::Picked => {
                let Some(PrimitiveResult::SkillOutput {
                    output,
                    held_bottom_below_ee_m,
                }) = result
                else {
                    return protocol_error("picked");
                };
                if !truthy(output.get("ok")) {
                    let out = output.clone();
                    self.stage = CarryStage::Output;
                    self.res = out;
                    self.q
                        .0
                        .push_back(Primitive::SetSupports { labels: vec![] });
                    return Step::act(self.q.0.pop_front().expect("queued"));
                }
                self.transfer(*held_bottom_below_ee_m)
            }
            CarryStage::Resume => {
                let jaw = arm(o).jaw_width_m;
                if !jaw.is_finite()
                    || jaw <= crate::skills::pick_program::GRIP_EMPTY_WIDTH_M
                    || feedback::opened(jaw, self.inp.scene.gripper_max_width_m)
                {
                    self.stage = CarryStage::Output;
                    self.res = json!({"ok":false,"fault":{"kind":"GripUnconfirmed"}});
                    return Step::act(Primitive::SetSupports { labels: vec![] });
                }
                self.transfer(self.inp.held_bottom_below_ee_m)
            }
            CarryStage::Placed => {
                let Some(PrimitiveResult::SkillOutput { output, .. }) = result else {
                    return protocol_error("placed");
                };
                self.res = output.clone();
                let clear = Primitive::SetSupports { labels: vec![] };
                let ok = truthy(output.get("ok"));
                if !ok
                    && output
                        .get("fault")
                        .and_then(|f| f.get("kind"))
                        .and_then(Value::as_str)
                        == Some("MidTransitSlip")
                {
                    self.stage = CarryStage::SlipRecover;
                    return self.q.act([clear, grip(false, 8), Primitive::ClearHeld]);
                }
                if let (true, Some(src)) = (ok, self.src.clone()) {
                    self.stage = CarryStage::ReadSrc;
                    return self
                        .q
                        .act([clear, Primitive::ReadTags { labels: vec![src] }]);
                }
                self.stage = CarryStage::Output;
                self.q.act([clear])
            }
            CarryStage::SlipRecover => {
                let ee = arm(o).ee_pos;
                let up = [
                    ee[0],
                    ee[1],
                    (ee[2] + 0.06).max(self.inp.scene.table_z + 0.25),
                ];
                let s = &self.inp.scene;
                let lift = Primitive::MoveTo {
                    xyz: up,
                    wrist: WristPose {
                        yaw_rad: Some(s.home_yaw),
                        tilt_deg: Some(0.0),
                        tilt_dir_rad: 0.0,
                    },
                    allow_contact_stall: true,
                    limits: MotionLimits::default(),
                };
                self.stage = CarryStage::SlipRetry;
                self.q.act([lift, Primitive::ObserveWorld])
            }
            CarryStage::SlipRetry => {
                if self.retry < self.max_retries && self.src.is_some() {
                    return self.retry_carry();
                }
                done(self.res.clone())
            }
            CarryStage::ReadSrc => {
                let Some(PrimitiveResult::Tags { tags }) = result else {
                    return protocol_error("read_src");
                };
                let (Some(Some(_)), Some(src)) = (tags.first(), self.src.clone()) else {
                    return Step::fail("PlacementUnverified", json!({}));
                };
                let Some(mut xyz) = self
                    .res
                    .get("release_xyz")
                    .and_then(|v| serde_json::from_value::<V3>(v.clone()).ok())
                else {
                    return protocol_error("release_xyz");
                };
                xyz[2] -= self.src_he[2];
                self.stage = CarryStage::Observed;
                self.q.act([
                    Primitive::HintRelease { label: src, xyz },
                    Primitive::ObserveWorld,
                ])
            }
            CarryStage::Observed => {
                let a = &self.inp.args;
                let verify = !self.src_is_plate
                    && self.dst.is_some()
                    && self.relation.is_empty()
                    && a.get("verify_placement").is_none_or(|v| truthy(Some(v)))
                    && !truthy(a.get("_clearing"));
                let (true, Some(src), Some(dst)) = (verify, self.src.clone(), self.dst.clone())
                else {
                    return done(self.res.clone());
                };
                self.stage = CarryStage::Verify(None);
                self.q.act([Primitive::ReadTags {
                    labels: vec![src, dst],
                }])
            }
            CarryStage::Verify(previous) => {
                let Some(PrimitiveResult::Tags { tags }) = result else {
                    return protocol_error("verify");
                };
                let (Some(Some(s)), Some(Some(d))) = (tags.first(), tags.get(1)) else {
                    return self.reobserve_release(json!({"missing_track":true}));
                };
                if !placement_visible(s, d) {
                    let held = truthy(self.res.get("held_at_release"));
                    if feedback::arrived(self.arrival, s.arrival, held) {
                        let seen = s.arrival.is_some_and(|a| a.seen);
                        self.res["placement_verified"] = json!(true);
                        self.res["reobserved"] = json!(self.refreshed);
                        self.res["verification"] =
                            json!(if seen { "appeared" } else { "out_of_sight" });
                        return done(self.res.clone());
                    }
                    self.arrival = s.arrival;
                    return self.reobserve_release(
                        json!({"label": self.src, "target": self.dst, "source_visibility":s.visibility,"target_visibility":d.visibility}),
                    );
                }
                // Advance the open gripper clock between two camera measurements.
                // A release hint alone is never a measurement.
                if let Some(first) = previous {
                    if !feedback::stable(first, s, d) {
                        return Step::fail(
                            "PlacementMoving",
                            json!({"label":self.src,"target":self.dst}),
                        );
                    }
                } else {
                    let (Some(src), Some(dst)) = (self.src.clone(), self.dst.clone()) else {
                        return protocol_error("missing_tracks");
                    };
                    self.stage = CarryStage::Verify(Some([s.pos_world, d.pos_world]));
                    return self.q.act([
                        grip(false, 3),
                        Primitive::ObserveWorld,
                        Primitive::ReadTags {
                            labels: vec![src, dst],
                        },
                    ]);
                }
                if !on_support(s, d) {
                    if self.retry < self.max_retries {
                        return self.retry_carry();
                    }
                    return done(json!({
                        "ok": false,
                        "fault": {
                            "kind": "PlacementVerificationFailed",
                            "label": self.src,
                            "target": self.dst,
                        },
                        "steps": null,
                    }));
                }
                self.res["placement_verified"] = json!(true);
                self.res["reobserved"] = json!(self.refreshed);
                done(self.res.clone())
            }
            CarryStage::Output => match result {
                Some(PrimitiveResult::SkillOutput { output, .. }) => done(output.clone()),
                _ => done(self.res.clone()),
            },
            CarryStage::Finished => protocol_error("finished"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn carry_input(args: Value) -> CarryInput {
        serde_json::from_value(json!({
            "name": "carry",
            "scene": {
                "table_z": 0.8, "gripper_max_width_m": 0.08, "home_yaw": 0.0,
                "ee_pos": [0.0, 0.0, 1.1], "ee_yaw": 0.0, "camera_xyz": null,
                "clusters": [], "wrist_servo_default": false, "held_object": null,
                "home_ee": [-0.1, 0.0, 1.1], "fingertip_reach_m": 0.0095
            },
            "tags": {
                "cup": { "pos_world": [0.0, 0.0, 0.85], "half_extents": [0.03, 0.03, 0.05] },
                "plate": { "pos_world": [0.2, 0.0, 0.81], "half_extents": [0.12, 0.12, 0.01], "is_thin_plate": true }
            },
            "held_label": null,
            "camera_axes_xy": [[1.0, 0.0], [0.0, 1.0]],
            "args": args,
        }))
        .unwrap()
    }

    /// Drive a carry; `place_out` is what the nested place returns, `rest_xy` where the cup is seen after.
    fn drive_carry(args: Value, place_out: Value, rest_xy: [f64; 2]) -> Vec<Step> {
        with_dropouts(args, place_out, rest_xy, 0)
    }

    fn with_dropouts(
        args: Value,
        place_out: Value,
        rest_xy: [f64; 2],
        mut misses: usize,
    ) -> Vec<Step> {
        let mut prog = Carry::new(carry_input(args));
        let mut steps = vec![prog.next(None)];
        for _ in 0..40 {
            let Step::Do { primitive } = steps.last().unwrap() else {
                break;
            };
            let result = match primitive {
                Primitive::RunSkill { name, .. } if name == "pick" => {
                    PrimitiveResult::SkillOutput {
                        output: json!({ "ok": true }),
                        held_bottom_below_ee_m: Some(0.05),
                    }
                }
                Primitive::RunSkill { .. } => PrimitiveResult::SkillOutput {
                    output: place_out.clone(),
                    held_bottom_below_ee_m: None,
                },
                Primitive::ReadTags { labels } if labels.len() == 2 && misses > 0 => {
                    misses -= 1;
                    PrimitiveResult::Tags {
                        tags: vec![None, None],
                    }
                }
                Primitive::ReadTags { labels } => PrimitiveResult::Tags {
                    tags: labels
                        .iter()
                        .map(|l| {
                            Some(TagView {
                                pos_world: if l == "cup" {
                                    [rest_xy[0], rest_xy[1], 0.85]
                                } else {
                                    [0.2, 0.0, 0.81]
                                },
                                half_extents: if l == "cup" {
                                    [0.03, 0.03, 0.05]
                                } else {
                                    [0.12, 0.12, 0.01]
                                },
                                visibility: Some("Visible".into()),
                                arrival: None,
                            })
                        })
                        .collect(),
                },
                _ => PrimitiveResult::Done,
            };
            steps.push(prog.next(Some(&Outcome {
                arm: ArmReading::default(),
                result,
            })));
        }
        steps
    }

    fn ran(steps: &[Step], skill: &str) -> usize {
        steps.iter().filter(|s| matches!(s, Step::Do { primitive: Primitive::RunSkill { name, .. } } if name == skill)).count()
    }

    #[test]
    fn partial_payload_depth_does_not_lower_the_hand_into_a_plate() {
        let mut prog = Carry::new(carry_input(json!({})));
        prog.stage = CarryStage::Picked;
        prog.dst = Some("plate".into());
        prog.dst_xyz = [0.2, 0., 0.865];
        prog.floor_z = Some(0.8);
        let step = prog.next(Some(&Outcome {
            arm: ArmReading::default(),
            result: PrimitiveResult::SkillOutput {
                output: json!({"ok":true}),
                held_bottom_below_ee_m: Some(0.008),
            },
        }));
        assert!(
            matches!(step, Step::Do { primitive: Primitive::RunSkill {name,args} }
            if name == "place" && args["xyz"][2].as_f64().unwrap() >= 0.82 + 0.0095 - 1e-9)
        );
    }

    #[test]
    fn placement_requires_both_tracks_and_a_plausible_height() {
        let mut src = TagView {
            pos_world: [0., 0., 1.09],
            half_extents: [0.05, 0.05, 0.026],
            visibility: Some("Visible".into()),
            arrival: None,
        };
        let dst = TagView {
            pos_world: [0., 0., 0.91],
            half_extents: [0.068, 0.068, 0.01],
            visibility: Some("Visible".into()),
            arrival: None,
        };
        assert!(!on_support(&src, &dst));
        src.pos_world[2] = 0.94;
        assert!(on_support(&src, &dst));
        for state in ["Merged", "Occluded", "HeldByGripper"] {
            src.visibility = Some(state.into());
            assert!(!placement_visible(&src, &dst));
            assert!(!placement_visible(&dst, &src));
        }
    }

    /// Merged tracks throughout; `looks` are the arrival evidence of successive two-label reads.
    fn merged_carry(looks: &[Option<Arrival>], held: bool) -> Vec<Step> {
        let mut prog = Carry::new(carry_input(
            json!({"label":"cup","target_label":"plate","max_retries":0}),
        ));
        let mut looks = looks.iter().copied();
        let mut steps = vec![prog.next(None)];
        while let (Some(Step::Do { primitive }), true) = (steps.last(), steps.len() < 40) {
            let result = match primitive {
                Primitive::RunSkill { .. } => PrimitiveResult::SkillOutput {
                    output: json!({"ok":true,"release_xyz":[0.2,0.,0.86],"held_at_release":held}),
                    held_bottom_below_ee_m: Some(0.05),
                },
                Primitive::ReadTags { labels } => {
                    let arrival = if labels.len() == 2 {
                        looks.next().flatten()
                    } else {
                        None
                    };
                    let tag = TagView {
                        pos_world: [0.; 3],
                        half_extents: [0.03; 3],
                        visibility: Some("Merged".into()),
                        arrival,
                    };
                    PrimitiveResult::Tags {
                        tags: vec![Some(tag); labels.len()],
                    }
                }
                _ => PrimitiveResult::Done,
            };
            steps.push(prog.next(Some(&Outcome {
                arm: ArmReading::default(),
                result,
            })));
        }
        steps
    }

    #[test]
    fn a_merged_payload_is_placed_only_on_two_agreeing_arrivals() {
        let look = |seen| {
            Some(Arrival {
                seen,
                at: [0.2, 0., 0.9],
            })
        };
        for (looks, held, verdict) in [
            ([look(true), look(true)], false, Some("appeared")),
            ([look(false), look(false)], true, Some("out_of_sight")),
            ([look(false), look(false)], false, None),
            ([None, look(true)], true, None),
            ([look(true), None], true, None),
            ([None, None], true, None),
        ] {
            let steps = merged_carry(&looks, held);
            assert_eq!(ran(&steps, "place"), 1);
            match (steps.last(), verdict) {
                (Some(Step::Done { report }), Some(how)) => {
                    assert_eq!(report["placement_verified"], true);
                    assert_eq!(report["verification"], how);
                }
                (Some(Step::Fail { fault, .. }), None) => {
                    assert_eq!(fault["kind"], "PlacementUnverified")
                }
                (step, _) => panic!("{looks:?} {held}: {step:?}"),
            }
        }
    }

    #[test]
    fn dropout_requires_two_fresh_samples_and_only_one_release() {
        for misses in [1, 2] {
            let steps = with_dropouts(
                json!({"label":"cup","target_label":"plate"}),
                json!({"ok":true,"release_xyz":[0.2,0.,0.86]}),
                [0.2, 0.],
                misses,
            );
            assert_eq!(ran(&steps, "place"), 1);
            if misses == 1 {
                assert!(
                    matches!(steps.last(),Some(Step::Done{report}) if report["placement_verified"]==true && report["reobserved"]==true)
                );
                assert_eq!(steps.iter().filter(|s|matches!(s,Step::Do{primitive:Primitive::ReadTags{labels}} if labels.len()==2)).count(),3);
            } else {
                assert!(
                    matches!(steps.last(),Some(Step::Fail{fault,..}) if fault["kind"]=="PlacementUnverified")
                );
            }
        }
    }

    #[test]
    fn resume_skips_pick_and_checks_identity_and_jaw() {
        for (label, jaw) in [
            ("other", 0.01),
            ("cup", 0.001),
            ("cup", 0.078),
            ("cup", 0.012),
        ] {
            let mut input =
                carry_input(json!({"label":"cup","target_label":"plate","_resume":true}));
            input.held_label = Some(label.into());
            let mut program = Carry::new(input);
            let mut step = program.next(None);
            let mut places = 0;
            for _ in 0..10 {
                match step {
                    Step::Do {
                        primitive: Primitive::RunSkill { name, .. },
                    } => {
                        assert_eq!(name, "place");
                        places += 1;
                        break;
                    }
                    Step::Do { .. } => {
                        step = program.next(Some(&Outcome {
                            arm: ArmReading {
                                jaw_width_m: jaw,
                                ..Default::default()
                            },
                            result: PrimitiveResult::Done,
                        }))
                    }
                    _ => break,
                }
            }
            assert_eq!(places, usize::from(label == "cup" && jaw == 0.012));
        }
    }

    #[test]
    fn carry_retry_advances_rim_choice() {
        let steps = drive_carry(
            json!({"label":"cup","target_label":"plate","grasp_mode":"rim","_carry_retry":1}),
            json!({"ok":true,"release_xyz":[0.2,0.,0.86]}),
            [0.2, 0.],
        );
        assert!(steps.iter().any(|s|matches!(s,Step::Do{primitive:Primitive::RunSkill{name,args}} if name=="pick" && args["_pick_retry"]==1)));
    }

    /// Drive a tight placement; while entering, the hand ends `push(n)` metres along y from its target.
    fn drive_tight_place(push: impl Fn(usize) -> f64) -> (Vec<V3>, Step) {
        let scene = carry_input(json!({})).scene;
        let dst = [0.2, 0.1, 0.96];
        let mut prog = Place::new(PlaceInput {
            scene,
            held: HeldView {
                label: Some("book".into()),
                half_extents: Some([0.057, 0.018, 0.07]),
                bottom_below_ee_m: Some(0.11),
                ..Default::default()
            },
            supports: vec![],
            workspace_min: [-1.0; 3],
            args: json!({ "xyz": dst, "yaw_rad": 0.0, "_tight_axis": [0.0, 1.0], "_rim_z": 0.95 }),
        });
        let (mut entries, mut step, mut ee) = (vec![], prog.next(None), [0.0, 0.0, 1.1]);
        for _ in 0..80 {
            let Step::Do { primitive } = &step else { break };
            let mut reached = true;
            let mut jaw_width_m = 0.03;
            let result = match primitive {
                Primitive::PlanTransit { xy, hover_z, .. } => PrimitiveResult::Transit {
                    waypoints: Some(vec![[xy[0], xy[1], *hover_z]]),
                    min_clearance_m: 0.05,
                    worst_link: String::new(),
                },
                Primitive::CarryWaypoints { waypoints, .. } => {
                    ee = *waypoints.last().unwrap();
                    PrimitiveResult::Motion {
                        reached,
                        stalled: false,
                    }
                }
                Primitive::MoveTo { xyz, .. } => {
                    ee = *xyz;
                    if prog.stage == PlaceStage::Enter {
                        let aside = push(entries.len());
                        entries.push(*xyz);
                        ee[1] += aside;
                        reached = aside == 0.0;
                    }
                    PrimitiveResult::Motion {
                        reached,
                        stalled: !reached,
                    }
                }
                Primitive::Grip { .. } => {
                    jaw_width_m = 0.08;
                    PrimitiveResult::Done
                }
                _ => PrimitiveResult::Done,
            };
            let arm = ArmReading {
                ee_pos: ee,
                jaw_width_m,
                ..Default::default()
            };
            step = prog.next(Some(&Outcome { arm, result }));
        }
        (entries, step)
    }

    #[test]
    fn a_tight_entry_steps_away_from_the_wall_that_pushed_it() {
        for side in [1.0, -1.0] {
            let (tries, end) = drive_tight_place(|n| if n == 0 { side * 0.008 } else { 0.0 });
            assert_eq!(tries.len(), 2);
            assert!((tries[1][1] - tries[0][1] - side * FIT_SHIFT_M).abs() < 1e-9);
            assert!(matches!(end, Step::Done { .. }), "{end:?}");
        }
    }

    #[test]
    fn a_blocked_tight_entry_is_reported_with_the_payload_still_held() {
        let (tries, end) = drive_tight_place(|_| 0.008);
        assert_eq!(tries.len(), FIT_MAX_TRIES as usize);
        let Step::Fail { fault, .. } = end else {
            panic!("{end:?}")
        };
        assert_eq!(fault["kind"], json!("InsertionBlocked"));
    }

    /// A book-shaped payload carried into a compartment with the given measured opening.
    fn place_args_into(opening: Option<Opening>) -> Value {
        let mut inp = carry_input(json!({ "label": "book", "target_label": "slot" }));
        let tag = |p: V3, he: V3, container: bool| CarryTag {
            pos_world: Some(p),
            half_extents: Some(he),
            quat_world: Some([1.0, 0.0, 0.0, 0.0]),
            is_container: container,
            region_anchor: container,
            is_thin_plate: false,
            is_hollow_open: false,
        };
        inp.tags.insert(
            "book".into(),
            tag([0.0, 0.0, 0.87], [0.057, 0.018, 0.07], false),
        );
        inp.tags.insert(
            "slot".into(),
            tag([0.2, 0.0, 0.88], [0.05, 0.06, 0.07], true),
        );
        let mut prog = Carry::new(inp);
        let mut step = prog.next(None);
        for _ in 0..12 {
            let Step::Do { primitive } = &step else { break };
            let result = match primitive {
                Primitive::ReceptacleFloor { .. } => {
                    PrimitiveResult::Measured { value: Some(0.81) }
                }
                Primitive::ReceptacleOpening { .. } => PrimitiveResult::Opening { value: opening },
                Primitive::RunSkill { name, args } if name == "place" => return args.clone(),
                Primitive::RunSkill { .. } => PrimitiveResult::SkillOutput {
                    output: json!({ "ok": true }),
                    held_bottom_below_ee_m: Some(0.10),
                },
                _ => PrimitiveResult::Done,
            };
            step = prog.next(Some(&Outcome {
                arm: ArmReading::default(),
                result,
            }));
        }
        panic!("carry never placed: {step:?}")
    }

    #[test]
    fn carry_turns_a_book_along_a_narrow_slot_and_keeps_the_fingers_above_its_walls() {
        let slot = |half| {
            Some(Opening {
                center_xy: [0.21, 0.01],
                half_extents_xy: half,
                yaw_rad: 0.0,
            })
        };
        let args = place_args_into(slot([0.028, 0.062]));
        // The book's long side starts along x; the slot is long in y, and the grip is across the book.
        assert!(
            args["yaw_rad"].as_f64().unwrap().sin().abs() < 1e-9,
            "{args}"
        );
        assert!((args["xyz"][0].as_f64().unwrap() - 0.21).abs() < 0.01);
        assert!(args["xyz"][2].as_f64().unwrap() >= 0.95 + 0.0095);
        // Room to spare, or nothing measured: the wrist keeps its yaw.
        assert!(place_args_into(slot([0.1, 0.1]))["yaw_rad"].is_null());
        assert!(place_args_into(None)["yaw_rad"].is_null());
    }

    #[test]
    fn carry_verifies_where_the_object_came_to_rest() {
        let ok = json!({ "ok": true, "release_xyz": [0.2, 0.0, 0.86] });
        let steps = drive_carry(
            json!({ "label": "cup", "target_label": "plate" }),
            ok.clone(),
            [0.2, 0.01],
        );
        assert!(matches!(steps.last(), Some(Step::Done { report }) if report["ok"] == json!(true)));
        // Came to rest off the plate on the last allowed attempt -> verification fault.
        let args = json!({ "label": "cup", "target_label": "plate", "_carry_retry": 2 });
        let steps = drive_carry(args, ok.clone(), [0.5, 0.0]);
        let Some(Step::Done { report }) = steps.last() else {
            panic!()
        };
        assert_eq!(
            report["fault"]["kind"],
            json!("PlacementVerificationFailed")
        );
        // With retries left it re-runs the whole carry instead.
        let steps = drive_carry(
            json!({ "label": "cup", "target_label": "plate" }),
            ok,
            [0.5, 0.0],
        );
        assert_eq!(ran(&steps, "carry"), 1);
    }

    #[test]
    fn carry_recovers_from_mid_transit_slip_and_retries() {
        let slip = json!({ "ok": false, "fault": { "kind": "MidTransitSlip" } });
        let steps = drive_carry(
            json!({ "label": "cup", "target_label": "plate" }),
            slip.clone(),
            [0.0, 0.0],
        );
        assert_eq!(ran(&steps, "carry"), 1);
        assert!(steps.iter().any(|s| matches!(
            s,
            Step::Do {
                primitive: Primitive::ObserveWorld
            }
        )));
        let steps = drive_carry(
            json!({ "label": "cup", "target_label": "plate", "max_retries": 0 }),
            slip,
            [0.0, 0.0],
        );
        assert!(
            matches!(steps.last(), Some(Step::Done { report }) if report["fault"]["kind"] == json!("MidTransitSlip"))
        );
    }

    #[test]
    fn spiral_matches_the_two_ring_pattern() {
        let s = spiral_offsets();
        assert_eq!(s.len(), 8);
        assert!((s[0][0] - 0.0045).abs() < 1e-12 && s[0][1].abs() < 1e-12);
        let r = s[4][0].hypot(s[4][1]);
        assert!((r - 0.009).abs() < 1e-12 && (s[4][0] - s[4][1]).abs() < 1e-12);
    }

    #[test]
    fn hover_correction_is_bounded_and_ignores_low_clusters() {
        let plate = ClusterFootprint {
            centroid: [0.0, 0.0, 0.9],
            half_extents: [0.12, 0.12, 0.01],
        };
        let low = ClusterFootprint {
            centroid: [0.05, 0.0, 0.81],
            half_extents: [0.12, 0.12, 0.01],
        };
        let c = plate_hover_correction(&[low, plate], [0.0, 0.0, 1.0], [0.2, 0.0], 0.8);
        assert!((c[0] - 0.052).abs() < 1e-12 && c[1].abs() < 1e-12);
        assert_eq!(
            plate_hover_correction(&[], [0.0; 3], [0.2, 0.0], 0.8),
            [0.0, 0.0]
        );
    }
}
