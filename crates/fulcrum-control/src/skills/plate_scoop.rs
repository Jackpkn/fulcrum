//! Oblique plate scoop: grasp a plate wider than the gripper by tilting the hand, sliding the lower finger
//! under the rim from outside, and pinching the rim. Candidate directions are ranked by clearance from
//! neighbours, wrist twist and reach; the first whose wrist path (and, when known, the place path)
//! passes the collision check is executed. Ported from the LIBERO Python scoop with identical decisions.

use crate::motion::estimate_payload_mass_kg;
use crate::skills::pick_program::{
    ClusterFootprint, GRIP_EMPTY_WIDTH_M, PickInput, is_rolling_spheroid,
};
use crate::skills::program::{
    HeldUpdate, MotionLimits, Outcome, Primitive, PrimitiveResult, SkillProgram, Step, WristPose,
    measured_payload_kg, wrap_angle, yaw_near_home,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::f64::consts::PI;

/// One candidate scoop: approach above the rim outside the plate, slide in, pinch, lift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoopPlan {
    pub pre_scoop_xyz: [f64; 3],
    pub grasp_xyz: [f64; 3],
    pub lift_xyz: [f64; 3],
    pub yaw_rad: f64,
    pub tilt_deg: f64,
    pub tilt_dir_rad: f64,
    pub rim_offset_xy: [f64; 2],
}

impl ScoopPlan {
    fn flat(&self) -> WristPose {
        WristPose {
            yaw_rad: Some(self.yaw_rad),
            tilt_deg: Some(0.0),
            tilt_dir_rad: 0.0,
        }
    }

    fn tilted(&self) -> WristPose {
        WristPose {
            yaw_rad: Some(self.yaw_rad),
            tilt_deg: Some(self.tilt_deg),
            tilt_dir_rad: self.tilt_dir_rad,
        }
    }
}

fn plan_for_dir(
    center: [f64; 2],
    r_outer: f64,
    lip_top_z: f64,
    table_z: f64,
    tilt_deg: f64,
    home_yaw: f64,
    out_u: [f64; 2],
) -> ScoopPlan {
    let tilt_dir = (-out_u[1]).atan2(-out_u[0]);
    let tilt = tilt_deg.to_radians();
    // Finger-tip drop below the EE at this tilt (finger length/offset of the parallel gripper).
    let dz_lower = 0.0427 * tilt.sin() - 0.0036 * tilt.cos();
    let z_scoop = table_z + 0.0144 + dz_lower;
    let bite = 0.050f64.min(0.39 * r_outer);
    let (r_pre, r_scoop) = (r_outer + 0.025, (r_outer - bite).max(0.035));
    let pre = [center[0] + out_u[0] * r_pre, center[1] + out_u[1] * r_pre];
    let grasp = [
        center[0] + out_u[0] * r_scoop,
        center[1] + out_u[1] * r_scoop,
    ];
    ScoopPlan {
        pre_scoop_xyz: [pre[0], pre[1], z_scoop + 0.0020],
        grasp_xyz: [grasp[0], grasp[1], z_scoop],
        lift_xyz: [grasp[0], grasp[1], (lip_top_z + 0.19).max(table_z + 0.212)],
        yaw_rad: yaw_near_home(tilt_dir, home_yaw),
        tilt_deg,
        tilt_dir_rad: tilt_dir,
        rim_offset_xy: [grasp[0] - center[0], grasp[1] - center[1]],
    }
}

/// Plate rim lip measured by perception: top point and rim tilt.
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
pub struct PlateLip {
    pub xyz: Option<[f64; 3]>,
    pub tilt_rad: Option<f64>,
}

/// All valid scoop plans, best first (or the single plan along `preferred_out_xy`).
pub fn rank_scoop_candidates(
    center: [f64; 3],
    he: [f64; 3],
    table_z: f64,
    lip: Option<PlateLip>,
    clusters: &[ClusterFootprint],
    arm_base: [f64; 3],
    home_yaw: f64,
    preferred_out_xy: Option<[f64; 2]>,
) -> Vec<ScoopPlan> {
    let c = [center[0], center[1]];
    let r_outer = 0.5 * (he[0] + he[1]);
    let lip_top_z = lip
        .and_then(|l| l.xyz)
        .map_or(table_z + 2.0 * he[2], |x| x[2]);
    let tilt_deg = lip
        .and_then(|l| l.tilt_rad)
        .unwrap_or(0.39)
        .to_degrees()
        .clamp(22.2, 26.0);
    let plan = |u: [f64; 2]| plan_for_dir(c, r_outer, lip_top_z, table_z, tilt_deg, home_yaw, u);

    if let Some(v) = preferred_out_xy {
        let n = v[0].hypot(v[1]);
        if n > 1e-6 {
            return vec![plan([v[0] / n, v[1] / n])];
        }
    }
    // Comfortable reach point in front of the arm base.
    let sweet = [arm_base[0] + 0.34, arm_base[1]];
    let to_sweet = [sweet[0] - c[0], sweet[1] - c[1]];
    let base_ang = if to_sweet[0].hypot(to_sweet[1]) > 1e-4 {
        to_sweet[1].atan2(to_sweet[0])
    } else {
        PI
    };

    let mut scored: Vec<(f64, ScoopPlan)> = Vec::new();
    for k in 0..24 {
        let ang = -PI + k as f64 * (2.0 * PI / 24.0);
        let u = [ang.cos(), ang.sin()];
        if u[0] > -0.45 {
            continue; // the hand must come from the robot's side of the plate
        }
        let tdir = (-u[1]).atan2(-u[0]);
        let twist = wrap_angle(wrap_angle(tdir) - home_yaw)
            .abs()
            .min(wrap_angle(wrap_angle(tdir + PI) - home_yaw).abs());
        if twist > 55f64.to_radians() {
            continue;
        }
        let pre = [
            c[0] + u[0] * (r_outer + 0.025),
            c[1] + u[1] * (r_outer + 0.025),
        ];
        if pre[1].abs() > 0.248 || pre[0] < arm_base[0] + 0.21 {
            continue;
        }
        // Clearance at the finger entry and at the wrist overhang beyond it.
        let overhang = [
            c[0] + u[0] * (r_outer + 0.065),
            c[1] + u[1] * (r_outer + 0.065),
        ];
        let mut min_clear: f64 = 1.0;
        for cl in clusters {
            let cxy = [cl.centroid[0], cl.centroid[1]];
            if (cxy[0] - c[0]).hypot(cxy[1] - c[1]) < (0.65 * r_outer).max(0.04) {
                continue;
            }
            let reach = (cl.half_extents[0] * cl.half_extents[1]).max(1e-6).sqrt();
            let tall = if cl.half_extents[2] >= 0.055 {
                0.025
            } else {
                0.0
            };
            let d_pre = (pre[0] - cxy[0]).hypot(pre[1] - cxy[1]) - reach - tall;
            let d_ovh = (overhang[0] - cxy[0]).hypot(overhang[1] - cxy[1]) - reach - tall;
            min_clear = min_clear.min(d_pre).min(d_ovh);
        }
        let ang_pen = wrap_angle(ang - base_ang).abs();
        let y_span_pen = (u[1].abs() - 0.75).max(0.0) * 0.25 + (0.30 - u[1].abs()).max(0.0) * 0.15;
        scored.push((min_clear.min(0.11) - 0.055 * ang_pen - y_span_pen, plan(u)));
    }
    if scored.is_empty() {
        return vec![plan([base_ang.cos(), base_ang.sin()])];
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)); // stable
    scored.into_iter().map(|(_, p)| p).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Start,
    CheckApproach,
    CheckPlace,
    Transit,
    Approach,
    Lift,
    Weigh,
    EmptyRetreat,
    EmptyHome,
    Finished,
}

pub struct ScoopPick {
    input: PickInput,
    stage: Stage,
    queue: VecDeque<Primitive>,
    candidates: Vec<ScoopPlan>,
    next_candidate: usize,
    chosen: Option<ScoopPlan>,
    last_check: Option<Value>,
    hover_z: f64,
    jaw: f64,
    exclude: Vec<String>,
    retry: u32,
    max_retries: u32,
}

fn arg_xy(v: &Value, k: &str) -> Option<[f64; 2]> {
    let a = v.get(k)?.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
}

fn arg_xyz(v: &Value, k: &str) -> Option<[f64; 3]> {
    let a = v.get(k)?.as_array()?;
    Some([
        a.first()?.as_f64()?,
        a.get(1)?.as_f64()?,
        a.get(2)?.as_f64()?,
    ])
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

impl ScoopPick {
    pub fn new(input: PickInput) -> Self {
        let a = &input.args;
        let retry = a.get("_pick_retry").and_then(Value::as_u64).unwrap_or(0) as u32;
        let max_retries = a.get("max_retries").and_then(Value::as_u64).unwrap_or(2) as u32;
        Self {
            exclude: input.label.clone().into_iter().collect(),
            input,
            stage: Stage::Start,
            queue: VecDeque::new(),
            candidates: Vec::new(),
            next_candidate: 0,
            chosen: None,
            last_check: None,
            hover_z: 0.0,
            jaw: 0.0,
            retry,
            max_retries,
        }
    }

    fn center_and_extents(&self) -> ([f64; 3], [f64; 3]) {
        let a = &self.input.args;
        match (arg_xyz(a, "start_xyz"), &self.input.object) {
            (Some(xyz), _) => (xyz, arg_xyz(a, "half_extents").unwrap_or([0.0; 3])),
            (None, Some(o)) => {
                let mut p = o.pos_world;
                if let Some(off) = arg_xyz(a, "offset_xyz") {
                    (0..3).for_each(|i| p[i] += off[i]);
                }
                (p, o.half_extents)
            }
            (None, None) => ([0.0; 3], [0.0; 3]),
        }
    }

    fn approach_check(&self, c: &ScoopPlan) -> Primitive {
        let s = &self.input.scene;
        let hz = c.lift_xyz[2].max(s.table_z + 0.24);
        let stage_z = (c.pre_scoop_xyz[2] + 0.08).max(s.table_z + 0.12);
        Primitive::CheckPath {
            waypoints: vec![
                [c.pre_scoop_xyz[0], c.pre_scoop_xyz[1], hz],
                [c.pre_scoop_xyz[0], c.pre_scoop_xyz[1], stage_z],
                c.pre_scoop_xyz,
                c.grasp_xyz,
            ],
            wrists: Some(vec![c.flat(), c.tilted(), c.tilted(), c.tilted()]),
            start: c.flat(),
            end: c.tilted(),
            exclude: self.exclude.clone(),
            n_samples: 9,
            min_clearance_m: 0.014,
        }
    }

    /// Carrying this scoop down onto the planned place target must also be clear.
    fn place_check(&self, c: &ScoopPlan) -> Option<Primitive> {
        let a = &self.input.args;
        let t = arg_xyz(a, "_place_target_xyz")?;
        let s = &self.input.scene;
        let xy = [t[0] + c.rim_offset_xy[0], t[1] + c.rim_offset_xy[1]];
        let hz = (t[2] + 0.14).max(s.table_z + 0.19);
        let tz = (s.table_z + 0.038).max(t[2]);
        let mut exclude = self.exclude.clone();
        if let Some(extra) = a.get("_place_exclude_labels").and_then(Value::as_array) {
            exclude.extend(
                extra
                    .iter()
                    .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string)),
            );
        }
        Some(Primitive::CheckPath {
            waypoints: vec![[xy[0], xy[1], hz], [xy[0], xy[1], tz]],
            wrists: Some(vec![c.tilted(), c.tilted()]),
            start: c.tilted(),
            end: c.tilted(),
            exclude,
            n_samples: 6,
            min_clearance_m: 0.010,
        })
    }

    fn act(&mut self, prims: impl IntoIterator<Item = Primitive>) -> Step {
        self.queue.extend(prims);
        Step::act(
            self.queue
                .pop_front()
                .expect("act requires at least one primitive"),
        )
    }

    fn fail(&mut self, fault: Value) -> Step {
        self.stage = Stage::Finished;
        Step::Fail {
            fault,
            report: json!({ "grasp_mode": "plate_scoop" }),
        }
    }

    /// Check the next candidate's approach, or fail when none is left.
    fn next_candidate(&mut self, prefix: Vec<Primitive>) -> Step {
        let Some(c) = self.candidates.get(self.next_candidate).copied() else {
            let tz = self.input.scene.table_z;
            let e = self.last_check.clone().unwrap_or_else(|| {
                json!({
                    "colliding_link": "gripper0_hand_collision",
                    "obstacle_id": "unknown",
                    "collision_z_m": ((tz + 0.10) * 1e3).round() / 1e3,
                    "clearance_m": -0.01,
                    "message": "REFUSED: wrist scoop overhang blocked",
                })
            });
            let field = |k: &str| e.get(k).cloned().unwrap_or(Value::Null);
            return self.fail(json!({
                "kind": "WristSweptCollision",
                "colliding_link": field("colliding_link"),
                "obstacle_id": field("obstacle_id"),
                "collision_z_m": field("collision_z_m"),
                "clearance_m": field("clearance_m"),
                "message": field("message"),
            }));
        };
        self.next_candidate += 1;
        self.stage = Stage::CheckApproach;
        let check = self.approach_check(&c);
        self.act(prefix.into_iter().chain([check]))
    }

    fn choose(&mut self, c: ScoopPlan) -> Step {
        self.chosen = Some(c);
        self.hover_z = c.lift_xyz[2].max(self.input.scene.table_z + 0.24);
        self.stage = Stage::Transit;
        self.act([
            Primitive::Phase {
                name: "approach".into(),
            },
            Primitive::Grip {
                closed: false,
                settle_steps: 8,
            },
            Primitive::PlanTransit {
                xy: [c.pre_scoop_xyz[0], c.pre_scoop_xyz[1]],
                hover_z: self.hover_z,
                exclude: self.exclude.clone(),
            },
        ])
    }

    fn grasp_moves(&self, c: &ScoopPlan) -> Vec<Primitive> {
        let s = &self.input.scene;
        let he = self.center_and_extents().1;
        let stage = [
            c.pre_scoop_xyz[0],
            c.pre_scoop_xyz[1],
            (c.pre_scoop_xyz[2] + 0.08).max(s.table_z + 0.12),
        ];
        let mv = |xyz: [f64; 3], limits: MotionLimits| Primitive::MoveTo {
            xyz,
            wrist: c.tilted(),
            allow_contact_stall: true,
            limits,
        };
        vec![
            mv(stage, MotionLimits::full(None, 0.014, 45, None)),
            Primitive::Phase {
                name: "scoop_slide".into(),
            },
            mv(
                c.pre_scoop_xyz,
                MotionLimits::full(Some(110), 0.004, 120, Some(0.45)),
            ),
            mv(
                c.grasp_xyz,
                MotionLimits::full(Some(135), 0.003, 140, Some(0.42)),
            ),
            Primitive::Phase {
                name: "grasp_close".into(),
            },
            Primitive::Grip {
                closed: true,
                settle_steps: 26,
            },
            Primitive::SetHeld(HeldUpdate {
                plate_scoop: Some([
                    c.yaw_rad,
                    c.tilt_deg,
                    c.tilt_dir_rad,
                    -c.tilt_dir_rad.cos(),
                    -c.tilt_dir_rad.sin(),
                ]),
                payload_mass_kg: Some(estimate_payload_mass_kg(he, true)),
                half_extents: Some(he),
                ..Default::default()
            }),
            Primitive::Phase {
                name: "carry".into(),
            },
            mv(
                c.lift_xyz,
                MotionLimits::full(Some(95), 0.025, 60, Some(0.38)),
            ),
        ]
    }
}

impl SkillProgram for ScoopPick {
    fn next(&mut self, outcome: Option<&Outcome>) -> Step {
        if let Some(p) = self.queue.pop_front() {
            return Step::act(p);
        }
        let s = self.input.scene.clone();
        let home = WristPose {
            yaw_rad: Some(s.home_yaw),
            tilt_deg: Some(0.0),
            tilt_dir_rad: 0.0,
        };
        match (self.stage, outcome.map(|o| (&o.arm, &o.result))) {
            (Stage::Start, _) => {
                let (center, he) = self.center_and_extents();
                let lip = self.input.object.as_ref().and_then(|o| o.plate_lip);
                let preferred = arg_xy(&self.input.args, "scoop_out_xy");
                self.candidates = rank_scoop_candidates(
                    center,
                    he,
                    s.table_z,
                    lip,
                    &s.clusters,
                    s.arm_base_xyz,
                    s.home_yaw,
                    preferred,
                );
                let try_all = self
                    .input
                    .args
                    .get("auto_select_clear_azimuth")
                    .and_then(Value::as_bool)
                    .unwrap_or(true)
                    && preferred.is_none();
                if !try_all {
                    self.candidates.truncate(1);
                }
                let rolling = 2.0 * he[0].min(he[1]) > 0.03 && is_rolling_spheroid(he);
                self.next_candidate(vec![
                    Primitive::ClearHeld,
                    Primitive::SetHeld(HeldUpdate {
                        rolling: Some(rolling),
                        ..Default::default()
                    }),
                    Primitive::CaptureScene,
                ])
            }
            (Stage::CheckApproach, Some((_, PrimitiveResult::PathCheck { ok, detail }))) => {
                self.last_check = Some(detail.clone());
                let c = self.candidates[self.next_candidate - 1];
                if !ok {
                    return self.next_candidate(vec![]);
                }
                match self.place_check(&c) {
                    Some(check) => {
                        self.stage = Stage::CheckPlace;
                        self.act([check])
                    }
                    None => self.choose(c),
                }
            }
            (Stage::CheckPlace, Some((_, PrimitiveResult::PathCheck { ok, detail }))) => {
                self.last_check = Some(detail.clone());
                if !ok {
                    return self.next_candidate(vec![]);
                }
                let c = self.candidates[self.next_candidate - 1];
                self.choose(c)
            }
            (
                Stage::Transit,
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
                    return self.fail(json!({
                        "kind": "SweptCollision",
                        "link": worst_link,
                        "clearance_m": round4(*min_clearance_m),
                    }));
                };
                if arm.ee_pos[2] < self.hover_z - 0.04 {
                    wps.insert(0, [arm.ee_pos[0], arm.ee_pos[1], self.hover_z]);
                }
                let c = self.chosen.expect("chosen before transit");
                self.stage = Stage::Approach;
                let exclude = self.exclude.clone();
                self.act([Primitive::MoveWaypoints {
                    waypoints: wps,
                    wrist: c.flat(),
                    exclude,
                }])
            }
            (Stage::Approach, Some((_, PrimitiveResult::Motion { reached, stalled }))) => {
                if !reached {
                    let kind = if *stalled {
                        "SweptCollision"
                    } else {
                        "UnreachablePose"
                    };
                    self.stage = Stage::Finished;
                    return Step::fail(kind, json!({}));
                }
                let c = self.chosen.expect("chosen before approach");
                self.stage = Stage::Lift;
                let moves = self.grasp_moves(&c);
                self.act(moves)
            }
            (Stage::Lift, Some((arm, _))) => {
                self.jaw = arm.jaw_width_m;
                let c = self.chosen.expect("chosen before lift");
                if self.jaw <= GRIP_EMPTY_WIDTH_M {
                    self.stage = Stage::EmptyRetreat;
                    return self.act([
                        Primitive::ClearHeld,
                        Primitive::Grip {
                            closed: false,
                            settle_steps: 8,
                        },
                        Primitive::MoveTo {
                            xyz: [c.pre_scoop_xyz[0], c.pre_scoop_xyz[1], self.hover_z],
                            wrist: home,
                            allow_contact_stall: true,
                            limits: MotionLimits::default(),
                        },
                    ]);
                }
                self.stage = Stage::Weigh;
                self.act([Primitive::MeasurePayload])
            }
            (Stage::Weigh, Some((_, result))) => {
                self.stage = Stage::Finished;
                let c = self.chosen.expect("chosen before weigh");
                let mass = measured_payload_kg(result).map(|m| m.max(0.0));
                let held = HeldUpdate {
                    rim_offset_xy: Some(c.rim_offset_xy),
                    label: self.input.label.clone(),
                    initial_jaw_width_m: Some(self.jaw),
                    payload_mass_kg: mass,
                    ..Default::default()
                };
                Step::Done {
                    report: json!({
                        "report": {
                            "grasp_mode": "plate_scoop",
                            "jaw_width_m": round4(self.jaw),
                            "recovery_attempts": self.retry,
                            "payload_mass_kg": mass.map(|m| (m * 1e3).round() / 1e3),
                        },
                        "held": held,
                    }),
                }
            }
            (Stage::EmptyRetreat, Some(_)) => {
                if self.retry < self.max_retries {
                    self.stage = Stage::Finished;
                    return Step::Restart {
                        overrides: json!({ "auto_select_clear_azimuth": true, "_pick_retry": self.retry + 1 }),
                    };
                }
                self.stage = Stage::EmptyHome;
                self.act([Primitive::MoveTo {
                    xyz: s.home_ee,
                    wrist: home,
                    allow_contact_stall: true,
                    limits: MotionLimits::default(),
                }])
            }
            (Stage::EmptyHome, Some(_)) => {
                let (jaw, retries) = (round4(self.jaw), self.retry);
                self.fail(json!({ "kind": "GripperEmpty", "jaw_width_m": jaw, "retries": retries }))
            }
            (stage, _) => {
                self.stage = Stage::Finished;
                Step::fail("ProtocolError", json!({ "stage": format!("{stage:?}") }))
            }
        }
    }
}
