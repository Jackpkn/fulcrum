//! Ten-step tabletop task with a person moving two objects while the robot works.
//!
//! Panda + depth perception; scores use simulator ground truth. `TASK_SEEDS=1-6` picks layouts,
//! `TASK_POLICY=once|repair|both`, `TASK_RECORD=<dir>` saves every run for rendering.

mod common;

use fulcrum_control::task::{Event, Goal, Policy, Step, TaskRunner};
use fulcrum_control::{ArmState, KinematicsFrame, ManipulationKernel, RobotBackend};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{
    CameraSpec, HelperSetup, MujocoBackend, ObjectShape, PerceptionMode, RobotPreset, SceneExtras,
    SceneObjectSpec, default_kernel_config,
};
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use fulcrum_types::{CommandOp, ObjectKey, RobotSpec};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};

struct Item {
    name: &'static str,
    shape: ObjectShape,
    half: [f64; 3],
    mass: f64,
    rgb: [f32; 3],
    start: [f64; 2],
}

const fn item(
    name: &'static str,
    shape: ObjectShape,
    half: [f64; 3],
    mass: f64,
    rgb: [f32; 3],
    start: [f64; 2],
) -> Item {
    Item {
        name,
        shape,
        half,
        mass,
        rgb,
        start,
    }
}

const CRATE: usize = 0;
const BASE: usize = 1;
const CUBE_A: usize = 2;
const CUBE_B: usize = 3;
const CAN: usize = 4;
const BAR: usize = 5;

const ITEMS: [Item; 6] = [
    item(
        "crate",
        ObjectShape::Box,
        [0.068, 0.058, 0.028],
        0.38,
        [0.55, 0.36, 0.85],
        [0.38, -0.28],
    ),
    item(
        "base",
        ObjectShape::Box,
        [0.045, 0.045, 0.025],
        0.40,
        [0.20, 0.68, 0.42],
        [0.58, 0.00],
    ),
    item(
        "cube_a",
        ObjectShape::Box,
        [0.024, 0.024, 0.024],
        0.12,
        [0.90, 0.24, 0.20],
        [0.40, -0.06],
    ),
    item(
        "cube_b",
        ObjectShape::Box,
        [0.021, 0.021, 0.030],
        0.12,
        [0.95, 0.78, 0.15],
        [0.56, -0.15],
    ),
    item(
        "can",
        ObjectShape::Cylinder,
        [0.028, 0.028, 0.040],
        0.18,
        [0.20, 0.50, 0.90],
        [0.58, -0.29],
    ),
    item(
        "bar",
        ObjectShape::Box,
        [0.052, 0.018, 0.022],
        0.14,
        [0.95, 0.50, 0.15],
        [0.42, 0.12],
    ),
];

#[derive(Clone, Copy)]
enum To {
    Spot([f64; 2]),
    Top(usize),
}

/// (skill, object, destination)
const PLAN: [(CommandOp, usize, To); 10] = [
    (CommandOp::Stack, CUBE_A, To::Top(BASE)),
    (CommandOp::Carry, CAN, To::Spot([0.56, 0.26])),
    (CommandOp::Carry, BAR, To::Spot([0.42, 0.30])),
    (CommandOp::Push, CRATE, To::Spot([0.40, -0.10])),
    (CommandOp::Stack, CUBE_B, To::Top(CRATE)),
    (CommandOp::Carry, CAN, To::Spot([0.58, -0.28])),
    (CommandOp::Carry, CUBE_A, To::Spot([0.44, 0.12])),
    (CommandOp::Stack, CUBE_B, To::Top(BASE)),
    (CommandOp::Push, CRATE, To::Spot([0.38, -0.27])),
    (CommandOp::Carry, BAR, To::Spot([0.42, -0.05])),
];

/// Where a helper arm beside the table could hold its camera.
const SIDE_CAM: CameraSpec = CameraSpec {
    name: "side_cam",
    pos: [0.50, 0.62, 0.50],
    target: [0.48, 0.0, 0.03],
};

/// `TASK_HELPER=hold|follow` adds a second arm with a camera on the far side of the table;
/// `TASK_CALIBRATION=mm,deg` shifts and turns where that camera is believed to be.
fn helper() -> Option<HelperSetup> {
    let follow = match std::env::var("TASK_HELPER").as_deref() {
        Ok("follow") => true,
        Ok("hold") => false,
        _ => return None,
    };
    let error = std::env::var("TASK_CALIBRATION").unwrap_or_else(|_| "0,0".into());
    let (mm, deg) = error.split_once(',').expect("TASK_CALIBRATION=mm,deg");
    let shift = mm.parse::<f64>().expect("mm") / 1000.0 / 3f64.sqrt();
    let turn = deg.parse::<f64>().expect("deg").to_radians() / 3f64.sqrt();
    let mut eyes = vec![[0.50, 0.70, 0.52]];
    for x in [0.30, 0.42, 0.54, 0.66] {
        for y in [0.66, 0.74] {
            eyes.extend([0.42, 0.50, 0.60].map(|z| [x, y, z]));
        }
    }
    Some(HelperSetup {
        base: [0.50, 1.12],
        base_yaw_rad: -std::f64::consts::FRAC_PI_2,
        eyes,
        look_at: SIDE_CAM.target,
        follow,
        gives_way: true,
        calibration_error: ([shift, -shift, shift], [turn, turn, -turn]),
    })
}

struct Rng(u64);
impl Rng {
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
    }
}

/// A person who picks up a random free object at scheduled moments and puts it 5-9 cm away.
struct Person {
    inner: MujocoBackend,
    ticks: u64,
    rng: Rng,
    due: Vec<u64>,
    moved: Vec<(u64, &'static str)>,
}

fn center(mj: &MujocoBackend, i: usize) -> [f64; 3] {
    common::body_center(mj, ITEMS[i].name).map(f64::from)
}

fn reach(i: usize) -> f64 {
    ITEMS[i].half[0].hypot(ITEMS[i].half[1])
}

impl Person {
    fn act(&mut self) -> bool {
        let hand = self.inner.forward_kinematics(&self.inner.state().q).ee_pos;
        let at: Vec<[f64; 3]> = (0..ITEMS.len()).map(|i| center(&self.inner, i)).collect();
        let gap = |a: [f64; 3], b: [f64; 3]| (a[0] - b[0]).hypot(a[1] - b[1]);
        for _ in 0..60 {
            let i = self.rng.range(0.0, ITEMS.len() as f64) as usize;
            let loaded = (0..ITEMS.len())
                .any(|j| j != i && at[j][2] > at[i][2] + 0.02 && gap(at[i], at[j]) < reach(i));
            if loaded || gap(at[i], [hand.x, hand.y, 0.0]) < reach(i) + 0.12 {
                continue;
            }
            let (a, d) = (self.rng.range(0.0, 6.283), self.rng.range(0.05, 0.09));
            let to = [
                at[i][0] + d * a.cos(),
                at[i][1] + d * a.sin(),
                ITEMS[i].half[2],
            ];
            let clear =
                (0..ITEMS.len()).all(|j| j == i || gap(to, at[j]) > reach(i) + reach(j) + 0.02);
            let inside = (0.36..0.62).contains(&to[0]) && (-0.33..0.33).contains(&to[1]);
            if clear && inside && gap(to, [hand.x, hand.y, 0.0]) > reach(i) + 0.12 {
                self.inner
                    .simulate_human_nudge(ITEMS[i].name, to)
                    .expect("nudge");
                self.moved
                    .push((self.inner.state().timestamp_ns, ITEMS[i].name));
                return true;
            }
        }
        false
    }
}

impl RobotBackend for Person {
    fn spec(&self) -> &RobotSpec {
        self.inner.spec()
    }
    fn state(&self) -> ArmState {
        self.inner.state()
    }
    fn forward_kinematics(&self, q: &[f64]) -> KinematicsFrame {
        self.inner.forward_kinematics(q)
    }
    fn forward_kinematics_capsules(
        &self,
        q: &[f64],
        out: &mut CapsuleSetSoA,
    ) -> (Vector3<f64>, Matrix3<f64>) {
        self.inner.forward_kinematics_capsules(q, out)
    }
    fn dynamics(&self, q: &[f64], qdot: &[f64]) -> (DMatrix<f64>, DVector<f64>) {
        self.inner.dynamics(q, qdot)
    }
    fn live_kin_and_dyn(&self) -> (ArmState, KinematicsFrame, DMatrix<f64>, DVector<f64>) {
        self.inner.live_kin_and_dyn()
    }
    fn step_torque(&mut self, tau_nm: &[f64], gripper_width_m: f64) {
        self.ticks += 1;
        // If nothing is free to move right now, try again a moment later.
        if self.due.first().is_some_and(|t| self.ticks >= *t) && self.ticks % 100 == 0 && self.act()
        {
            self.due.remove(0);
        }
        self.inner.step_torque(tau_nm, gripper_width_m);
    }
    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud: &mut PointCloudSoA) {
        self.inner.perceive_into_memory(mem, cloud);
    }
}

fn truth_holds(mj: &MujocoBackend, object: usize, to: To) -> bool {
    let c = center(mj, object);
    match to {
        To::Spot(p) => {
            (c[0] - p[0]).hypot(c[1] - p[1]) < 0.045 && c[2] < ITEMS[object].half[2] + 0.02
        }
        To::Top(b) => {
            let o = center(mj, b);
            (c[0] - o[0]).hypot(c[1] - o[1]) < ITEMS[b].half[1] && c[2] > o[2] + ITEMS[b].half[2]
        }
    }
}

struct Row {
    seed: u64,
    policy: Policy,
    line: String,
    success: bool,
    claimed: bool,
    steps_done: usize,
}

fn run(seed: u64, policy: Policy) -> Row {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut yaws = Vec::new();
    let specs: Vec<SceneObjectSpec> = ITEMS
        .iter()
        .map(|o| {
            yaws.push(rng.range(-0.4, 0.4));
            SceneObjectSpec {
                name: o.name.into(),
                pos: [
                    o.start[0] + rng.range(-0.015, 0.015),
                    o.start[1] + rng.range(-0.015, 0.015),
                    o.half[2],
                ],
                half_extents: o.half,
                mass_kg: o.mass,
                rgba: [o.rgb[0], o.rgb[1], o.rgb[2], 1.0],
                shape: o.shape,
                com_offset: if o.name == "crate" {
                    [rng.range(-0.03, 0.03), rng.range(-0.025, 0.025), 0.0]
                } else {
                    [0.0; 3]
                },
            }
        })
        .collect();
    let extras = SceneExtras {
        camera: Some(SIDE_CAM),
        ..Default::default()
    };
    let mut mj = match helper() {
        Some(setup) => MujocoBackend::new_with_helper(&specs, &yaws, &extras, 0.001, setup),
        None => {
            MujocoBackend::new_benchmark(RobotPreset::FrankaPanda, &specs, &yaws, &extras, 0.001)
        }
    }
    .expect("backend");
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    let views = std::env::var("TASK_VIEWS").unwrap_or_else(|_| "overhead_cam+front_cam".into());
    mj.use_cameras(&views.split('+').collect::<Vec<_>>());
    let cfg = default_kernel_config(mj.spec().clone()).expect("cfg");
    let mut kernel = ManipulationKernel::new(cfg, 7).expect("kernel");
    let keys: Vec<ObjectKey> = specs
        .iter()
        .map(|s| common::tag_nearest(&mut kernel, &mut mj, &s.name, [s.pos[0], s.pos[1]]))
        .collect();
    let tag = format!(
        "{}_{seed}",
        if policy == Policy::Once {
            "once"
        } else {
            "repair"
        }
    );
    let dir = std::env::var("TASK_RECORD").ok();
    if let Some(d) = &dir {
        mj.record_to(format!("{d}/{tag}.jsonl").as_ref())
            .expect("record");
    }
    let steps: Vec<Step> = PLAN
        .iter()
        .map(|&(op, o, to)| Step {
            op,
            object: keys[o],
            goal: match to {
                To::Spot(p) => Goal::At([p[0] as f32, p[1] as f32, ITEMS[o].half[2] as f32]),
                To::Top(b) => Goal::On(keys[b]),
            },
        })
        .collect();
    let t0 = mj.state().timestamp_ns;
    let mut person = Person {
        inner: mj,
        ticks: 0,
        due: vec![
            rng.range(8_000.0, 40_000.0) as u64,
            rng.range(50_000.0, 100_000.0) as u64,
        ],
        rng,
        moved: Vec::new(),
    };
    let mut events: Vec<(u64, Event)> = Vec::new();
    let report = TaskRunner::new(&mut kernel, policy).run(&mut person, &steps, &mut |t, e| {
        events.push((t, e));
    });
    let secs = |t: u64| (t - t0) as f64 / 1e9;
    if let Some(d) = &dir {
        let text: Vec<_> = events
            .iter()
            .map(|(t, e)| (secs(*t), format!("{e:?}")))
            .chain(
                person
                    .moved
                    .iter()
                    .map(|(t, n)| (secs(*t), format!("PERSON {n}"))),
            )
            .collect();
        std::fs::write(
            format!("{d}/{tag}.events.json"),
            serde_json::to_vec(&text).expect("json"),
        )
        .expect("events");
    }
    let mj = &person.inner;
    let last: Vec<usize> = (0..PLAN.len())
        .filter(|&i| PLAN[i + 1..].iter().all(|l| l.1 != PLAN[i].1))
        .collect();
    let wrong: Vec<usize> = last
        .into_iter()
        .filter(|&i| !truth_holds(mj, PLAN[i].1, PLAN[i].2))
        .map(|i| i + 1)
        .collect();
    let steps_done = report.stuck_at.unwrap_or(PLAN.len());
    let success = report.finished && wrong.is_empty();
    let faults: Vec<String> = events
        .iter()
        .filter_map(|(_, e)| match e {
            Event::Fault { step, fault } => Some(format!("{}:{:?}", step + 1, fault.kind)),
            Event::NotConfirmed { step } => Some(format!("{}:unconfirmed", step + 1)),
            Event::Undone { step } => Some(format!("{}:undone", step + 1)),
            _ => None,
        })
        .collect();
    let line = format!(
        "seed {seed:>3} {tag:<11} {} steps {steps_done:>2}/10 cmds {:>2} time {:>5.0}s wrong {wrong:?} moved {:?} | {}",
        if success { "SUCCESS" } else { "failed " },
        report.commands,
        secs(mj.state().timestamp_ns),
        person.moved.iter().map(|m| m.1).collect::<Vec<_>>(),
        faults.join(" "),
    );
    println!("{line}");
    if let Some(a) = mj.helper_audit() {
        println!("helper views {} {a:?}", mj.helper_views());
    }
    Row {
        seed,
        policy,
        line,
        success,
        claimed: report.finished,
        steps_done,
    }
}

#[test]
#[ignore = "minutes long; run explicitly with --ignored"]
fn ten_step_task_with_a_person_in_the_way() {
    let seeds = std::env::var("TASK_SEEDS").unwrap_or_else(|_| "1-4".into());
    let (a, b) = seeds.split_once('-').expect("TASK_SEEDS=first-last");
    let (a, b): (u64, u64) = (a.parse().expect("seed"), b.parse().expect("seed"));
    let policies: &[Policy] = match std::env::var("TASK_POLICY").as_deref() {
        Ok("once") => &[Policy::Once],
        Ok("repair") => &[Policy::CheckAndRepair],
        _ => &[Policy::Once, Policy::CheckAndRepair],
    };
    let jobs: Vec<_> = policies
        .iter()
        .flat_map(|&p| (a..=b).map(move |s| (s, p)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get() * 6 / 10)
        .max(1);
    let mut rows: Vec<Row> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    while let Some(&(seed, p)) =
                        jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        out.push(run(seed, p));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("worker"))
            .collect()
    });
    rows.sort_by_key(|r| (r.policy == Policy::CheckAndRepair, r.seed));
    println!("---- summary");
    for &p in policies {
        let r: Vec<_> = rows.iter().filter(|r| r.policy == p).collect();
        println!(
            "TASK SCORE {p:?}: success {}/{} mean steps {:.1} wrongly claimed done {}",
            r.iter().filter(|r| r.success).count(),
            r.len(),
            r.iter().map(|r| r.steps_done).sum::<usize>() as f64 / r.len() as f64,
            r.iter().filter(|r| r.claimed && !r.success).count(),
        );
    }
    assert!(rows.iter().all(|r| !r.line.is_empty()));
}
