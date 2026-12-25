//! The running workcell: a robot backend in which other things happen too, with a judge that watches.

use crate::events::{Change, Event, When};
use crate::goal::Milestone;
use crate::realism::{Motors, Realism};
use crate::scene::body;
use crate::task::{Episode, Request};
use fulcrum_control::fabric::GeometricFabricController;
use fulcrum_control::{ArmState, KinematicsFrame, RobotBackend};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{MujocoBackend, PerceptionMode, Photo};
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use fulcrum_types::RobotSpec;
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use serde::Serialize;

const DT_S: f64 = 0.001;
const SETTLE_S: f64 = 1.0;
/// A goal must still hold after this long without robot motion.
const REST_S: f64 = 0.5;
const JUDGE_EVERY: u64 = 100;
const HAND_EVERY: u64 = 4;
/// A person keeps this far from the robot's fingers.
const KEEP_AWAY_M: f64 = 0.15;
const CARRY_S: f64 = 0.7;
const CARRY_HEIGHT_M: f64 = 0.12;
const LIFTED_M: f64 = 0.03;

#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    pub done: bool,
    /// Share reached of the goals that did not already hold at the start.
    pub progress: f64,
    pub goals: Vec<(String, bool)>,
    pub sim_s: f64,
    /// Largest force (N) with which the robot or the thing in its hand pressed on anything else but the table.
    pub pressed_n: f64,
    /// When and on what that was.
    pub pressed_on: (f64, String),
    pub timed_out: bool,
    /// Whether any of the task's own surprises happened.
    pub surprised: bool,
    /// Everything a person or machine did.
    pub happened: Vec<(f64, String)>,
    /// Surprises that never found a safe moment, or whose condition never came.
    pub missed: Vec<String>,
}

struct Waiting {
    event: Event,
    /// Belongs to the task and not to the clutter around it.
    own: bool,
}

/// A thing on its way in a person's hand.
struct Carried {
    body: String,
    from: Vector3<f64>,
    to: Vector3<f64>,
    yaw_rad: f64,
    since: u64,
}

/// All a solver may use: the robot, its cameras, a clock and the second arm if there is one.
pub trait Workcell: RobotBackend {
    fn time_s(&self) -> f64;
    fn out_of_time(&self) -> bool;
    /// Joint targets (rad) and gripper opening (m) of the second arm.
    fn move_second_arm(&mut self, q: [f64; 7], opening_m: f64) -> Result<(), String>;
    fn second_arm_joints(&self) -> Option<[f64; 7]>;
    /// Colour picture (width, height) of a fixed camera.
    fn photo(&self, camera: &str, size: [usize; 2]) -> Result<Photo, String>;
}

pub struct World {
    mj: MujocoBackend,
    motors: Motors,
    goals: Vec<Milestone>,
    reached: Vec<bool>,
    waiting: Vec<Waiting>,
    surprised: bool,
    /// Set when the solver has stopped: nobody undoes work it can no longer check.
    solver_stopped: bool,
    has_second_arm: bool,
    carried: Vec<Carried>,
    happened: Vec<(f64, String)>,
    start_z: Vec<(String, f64)>,
    /// Loose objects and where they were in the first picture.
    settled: Vec<(String, [f64; 3])>,
    pressed: (f64, f64, String),
    tick: u64,
    limit: u64,
    at_limit: Option<Verdict>,
    given: Vec<bool>,
}

impl World {
    /// Build the scene, let everything come to rest and start the clock.
    pub fn new(ep: &Episode, realism: &Realism, seed: u64) -> Result<Self, String> {
        let mut scene = ep.scene.clone();
        let around = realism.dress(&mut scene, seed);
        let own = |own| move |event| Waiting { event, own };
        let waiting: Vec<Waiting> = ep
            .events
            .iter()
            .cloned()
            .map(own(true))
            .chain(around.into_iter().map(own(false)))
            .collect();
        let mut mj = MujocoBackend::new_workcell(&scene.finished_parts(), scene.second_arm, DT_S)?;
        for (name, mu) in realism.frictions(&scene, seed) {
            mj.set_friction(&name, mu)?;
        }
        mj.set_perception_mode(PerceptionMode::DepthRaycast);
        mj.set_depth_sensor(realism.sensor.clone());
        mj.set_camera_image(realism.camera);
        mj.set_eyes(realism.eyes.clone())?;
        let mut world = Self {
            mj,
            motors: realism.motors.clone(),
            goals: Vec::new(),
            reached: vec![false; ep.goals.len()],
            waiting: Vec::new(),
            surprised: false,
            solver_stopped: false,
            has_second_arm: scene.second_arm.is_some(),
            carried: Vec::new(),
            happened: Vec::new(),
            start_z: Vec::new(),
            settled: Vec::new(),
            pressed: (0.0, 0.0, String::new()),
            tick: 0,
            limit: u64::MAX,
            at_limit: None,
            given: Vec::new(),
        };
        world.rest(SETTLE_S);
        for (motor, value) in &scene.motors {
            world.mj.set_target(motor, *value);
        }
        for o in &scene.objects {
            let at = world.mj.body_pose(&body(&o.name)).ok_or("lost object")?.0;
            world.settled.push((o.name.clone(), at));
        }
        world.tick = 0;
        world.limit = (ep.limit_s / DT_S) as u64;
        world.goals = ep.goals.clone();
        world.given = world
            .goals
            .iter()
            .map(|g| g.goal.holds(&world.mj))
            .collect();
        world.start_z = lift_heights(&world.mj, &waiting)?;
        world.waiting = waiting;
        Ok(world)
    }

    pub fn record_to(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        self.mj.record_to(path)
    }

    /// Hold the arm still for a while.
    pub fn rest(&mut self, seconds: f64) {
        let spec = self.mj.spec().clone();
        let q0 = self.mj.state().q;
        for _ in 0..(seconds / DT_S) as u64 {
            let (st, _, _, h) = self.mj.live_kin_and_dyn();
            let tau = GeometricFabricController::safe_hold_torque(&spec, &h, &q0, &st.q, &st.qdot);
            self.step_torque(&tau, st.jaw_width_m);
        }
    }

    /// The request with every loose object pointed at where it came to rest.
    pub fn point(&self, request: &Request) -> Request {
        let mut request = request.clone();
        for p in request.pointed_mut() {
            if let Some((_, at)) = self.settled.iter().find(|(n, _)| *n == p.name) {
                p.at = [at[0], at[1]];
            }
        }
        request
    }

    /// Score the run. After the time limit nothing counts any more.
    pub fn finish(mut self) -> Verdict {
        self.solver_stopped = true;
        if self.at_limit.is_none() {
            self.rest(CARRY_S + REST_S);
        }
        self.at_limit.take().unwrap_or_else(|| self.judge())
    }

    /// Simulator access for tests and films, never for a solver.
    pub fn truth(&mut self) -> &mut MujocoBackend {
        &mut self.mj
    }

    /// True centre and half size of every loose object on the table (for the eye test).
    pub fn loose_things(&self) -> Vec<([f64; 3], [f64; 3])> {
        self.mj
            .inspect_scene_bodies()
            .iter()
            .filter(|o| self.settled.iter().any(|(n, _)| body(n) == o.name_str()))
            .map(|o| (o.center.map(f64::from), o.half_extents.map(f64::from)))
            .filter(|(at, _)| at[0] > 0.0)
            .collect()
    }

    pub fn judge(&self) -> Verdict {
        let goals: Vec<(String, bool)> = self
            .goals
            .iter()
            .zip(&self.reached)
            .map(|(g, r)| {
                (
                    g.label.clone(),
                    if g.ever { *r } else { g.goal.holds(&self.mj) },
                )
            })
            .collect();
        let work = self.given.iter().filter(|g| !**g).count();
        let ok = goals
            .iter()
            .zip(&self.given)
            .filter(|(g, given)| g.1 && !**given);
        let ok = ok.count();
        Verdict {
            done: goals.iter().all(|g| g.1),
            progress: ok as f64 / work.max(1) as f64,
            goals,
            sim_s: self.time_s(),
            pressed_n: self.pressed.0,
            pressed_on: (self.pressed.1, self.pressed.2.clone()),
            surprised: self.surprised,
            timed_out: self.tick >= self.limit,
            happened: self.happened.clone(),
            missed: self
                .waiting
                .iter()
                .map(|w| w.event.change.describe())
                .collect(),
        }
    }

    fn start_events(&mut self) {
        if self.solver_stopped {
            return;
        }
        let hand = self.mj.forward_kinematics(&self.mj.state().q).ee_pos;
        let clear = |p: [f64; 3]| (Vector3::from(p) - hand).norm() > KEEP_AWAY_M;
        for i in (0..self.waiting.len()).rev() {
            if !self.is_due(&self.waiting[i].event.when) {
                continue;
            }
            let ready = match &self.waiting[i].event.change {
                Change::Motor { .. } => true,
                Change::Move {
                    thing, to, room_m, ..
                } => {
                    let b = body(thing);
                    let at = self.mj.body_pose(&b).expect("checked at the start").0;
                    clear(at)
                        && clear(*to)
                        && !self.mj.robot_touches(&b)
                        && self.carried.iter().all(|c| c.body != b)
                        && self.has_room(&b, *to, *room_m)
                }
            };
            if ready {
                let Waiting { event, own } = self.waiting.remove(i);
                self.surprised |= own;
                self.happened.push((self.time_s(), event.change.describe()));
                self.start(event.change);
            }
        }
    }

    fn is_due(&self, when: &When) -> bool {
        match when {
            When::After(s) => self.time_s() >= *s,
            When::Lifted(thing) => {
                let b = body(thing);
                let z0 = self.start_z.iter().find(|(n, _)| *n == b).map(|z| z.1);
                let z = self.mj.body_pose(&b).map(|p| p.0[2]);
                self.mj.robot_touches(&b) && z.zip(z0).is_some_and(|(z, z0)| z > z0 + LIFTED_M)
            }
        }
    }

    fn has_room(&self, thing: &str, to: [f64; 3], room_m: f64) -> bool {
        room_m <= 0.0
            || self.mj.inspect_scene_bodies().iter().all(|o| {
                let d = (0..2)
                    .map(|i| (f64::from(o.center[i]) - to[i]).abs() - f64::from(o.half_extents[i]));
                o.name_str() == thing || d.fold(f64::MIN, f64::max) > room_m
            })
    }

    fn start(&mut self, change: Change) {
        match change {
            Change::Motor { name, value } => self.mj.set_target(&name, value),
            Change::Move {
                thing, to, yaw_rad, ..
            } => {
                let body = body(&thing);
                let from = self.mj.body_pose(&body).expect("checked at the start").0;
                self.carried.push(Carried {
                    body,
                    from: from.into(),
                    to: to.into(),
                    yaw_rad,
                    since: self.tick,
                });
            }
        }
    }

    fn move_carried(&mut self) {
        let tick = self.tick;
        for c in &self.carried {
            let s = ((tick - c.since) as f64 * DT_S / CARRY_S).min(1.0);
            let mut p = c.from + (c.to - c.from) * (s * s * (3.0 - 2.0 * s));
            p.z += CARRY_HEIGHT_M * (std::f64::consts::PI * s).sin();
            let name = c.body.trim_start_matches("obj_");
            self.mj
                .simulate_human_nudge_pose(name, p.into(), c.yaw_rad)
                .expect("checked at the start");
        }
        self.carried
            .retain(|c| ((tick - c.since) as f64) * DT_S < CARRY_S);
    }

    fn watch(&mut self) {
        for (g, r) in self.goals.iter().zip(&mut self.reached) {
            *r |= g.ever && g.goal.holds(&self.mj);
        }
    }
}

/// Start heights of things whose lift is waited for; also checks that every moved thing exists.
fn lift_heights(mj: &MujocoBackend, events: &[Waiting]) -> Result<Vec<(String, f64)>, String> {
    let find = |thing: &String| {
        let b = body(thing);
        let z = mj.body_pose(&b).ok_or(format!("no body {b}"))?.0[2];
        Ok::<_, String>((b, z))
    };
    let mut heights = Vec::new();
    for Waiting { event: e, .. } in events {
        if let Change::Move { thing, .. } = &e.change {
            find(thing)?;
        }
        if let When::Lifted(thing) = &e.when {
            heights.push(find(thing)?);
        }
    }
    Ok(heights)
}

impl Workcell for World {
    fn time_s(&self) -> f64 {
        self.tick as f64 * DT_S
    }
    fn out_of_time(&self) -> bool {
        self.at_limit.is_some()
    }
    fn move_second_arm(&mut self, q: [f64; 7], opening_m: f64) -> Result<(), String> {
        if !self.has_second_arm {
            return Err("there is only one arm here".into());
        }
        for (i, v) in q.into_iter().enumerate() {
            self.mj.set_target(&format!("h_act{}", i + 1), v);
        }
        self.mj
            .set_target("h_grip", (0.5 * opening_m).clamp(0.0, 0.04));
        Ok(())
    }
    fn second_arm_joints(&self) -> Option<[f64; 7]> {
        let joint = |i: usize| self.mj.joint_qpos(&format!("h_joint{}", i + 1));
        self.has_second_arm.then(|| std::array::from_fn(joint))
    }
    fn photo(&self, camera: &str, [w, h]: [usize; 2]) -> Result<Photo, String> {
        self.mj.photo(camera, w, h)
    }
}

impl RobotBackend for World {
    fn spec(&self) -> &RobotSpec {
        self.mj.spec()
    }
    fn state(&self) -> ArmState {
        self.mj.state()
    }
    fn forward_kinematics(&self, q: &[f64]) -> KinematicsFrame {
        self.mj.forward_kinematics(q)
    }
    fn forward_kinematics_capsules(
        &self,
        q: &[f64],
        out: &mut CapsuleSetSoA,
    ) -> (Vector3<f64>, Matrix3<f64>) {
        self.mj.forward_kinematics_capsules(q, out)
    }
    fn dynamics(&self, q: &[f64], qdot: &[f64]) -> (DMatrix<f64>, DVector<f64>) {
        self.mj.dynamics(q, qdot)
    }
    fn live_kin_and_dyn(&self) -> (ArmState, KinematicsFrame, DMatrix<f64>, DVector<f64>) {
        self.mj.live_kin_and_dyn()
    }

    fn step_torque(&mut self, tau_nm: &[f64], gripper_width_m: f64) {
        let real = self.motors.apply(tau_nm, &self.mj.state().qdot);
        self.mj.step_torque(&real, gripper_width_m);
        let (force, on) = self.mj.push_force();
        if force > self.pressed.0 {
            self.pressed = (force, self.tick as f64 * DT_S, on.into());
        }
        self.tick += 1;
        if self.tick % HAND_EVERY == 0 {
            self.move_carried();
        }
        if self.tick % JUDGE_EVERY == 0 {
            self.start_events();
            self.watch();
        }
        if self.tick >= self.limit && self.at_limit.is_none() {
            self.at_limit = Some(self.judge());
        }
    }

    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud: &mut PointCloudSoA) {
        self.mj.perceive_into_memory(mem, cloud);
    }
}
