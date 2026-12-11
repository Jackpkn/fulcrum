//! Gap-finder: a "human" moves the target while the VLM is thinking (before the command) or while a
//! skill is executing (mid-approach / mid-grasp / mid-carry). Every run must end in one of two
//! honest states: the skill ADAPTED and ground truth confirms success, or it stopped with a typed
//! `SafetyFault`. A receipt that says `ok` while the simulator disagrees is a SILENT failure — the
//! one outcome a VLM can never recover from, so it fails this suite.
//!
//! Run with `--nocapture` to see the full matrix; the adapted-rate is the harness score that
//! self-improvement iterations should raise without introducing silent failures.

use fulcrum_control::{ArmState, KinematicsFrame, ManipulationKernel, RobotBackend};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use fulcrum_types::{CommandOp, CommandPacket, FaultKind, ObjectKey, RobotSpec};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use std::fmt;

const OBJ: &str = "cube";
const START: [f64; 3] = [0.46, -0.10, 0.024];
const HALF: f64 = 0.024;
const CARRY_DEST: [f32; 3] = [0.40, 0.18, 0.024];
/// Ratchet: raise this whenever a harness change adapts to more disturbances; never lower it.
const MIN_ADAPTED: usize = 24;

// ---------------------------------------------------------------------------------------------
// Decorator: a RobotBackend that injects a scheduled human disturbance at a given control tick.
// ---------------------------------------------------------------------------------------------

struct Disturbance {
    at_tick: u64,
    to: [f64; 3],
}

struct DisturbedBackend {
    inner: MujocoBackend,
    ticks: u64,
    pending: Option<Disturbance>,
    fired_at: Option<u64>,
}

impl DisturbedBackend {
    fn new(inner: MujocoBackend) -> Self {
        Self {
            inner,
            ticks: 0,
            pending: None,
            fired_at: None,
        }
    }

    fn schedule(&mut self, at_tick: u64, to: [f64; 3]) {
        self.pending = Some(Disturbance {
            at_tick: self.ticks + at_tick,
            to,
        });
    }
}

impl RobotBackend for DisturbedBackend {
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
        if self
            .pending
            .as_ref()
            .is_some_and(|d| self.ticks >= d.at_tick)
        {
            let d = self.pending.take().expect("checked above");
            self.inner.simulate_human_nudge(OBJ, d.to).expect("nudge");
            self.fired_at = Some(self.ticks);
        }
        self.inner.step_torque(tau_nm, gripper_width_m);
    }
    fn perceive_into_memory(&self, mem: &mut WorldMemory, cloud: &mut PointCloudSoA) {
        self.inner.perceive_into_memory(mem, cloud);
    }
}

// ---------------------------------------------------------------------------------------------
// Scenario matrix
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Skill {
    Pick,
    Carry,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum When {
    /// Moved after the VLM observed the scene but before the command arrives.
    WhileVlmThinks,
    /// Moved after this fraction of the undisturbed run's control ticks.
    MidSkill(f64),
}

#[derive(Clone, Copy, Debug)]
enum Shift {
    Lateral(f64),
    OutOfReach,
}

impl Shift {
    fn destination(self) -> [f64; 3] {
        match self {
            Shift::Lateral(d) => [START[0], START[1] - d, HALF],
            Shift::OutOfReach => [1.10, START[1], HALF],
        }
    }
    /// A capable harness is expected to adapt to reachable shifts before the command starts.
    fn reachable(self) -> bool {
        matches!(self, Shift::Lateral(_))
    }
}

#[derive(Debug)]
enum Outcome {
    Adapted,
    SafeFault(FaultKind),
    Silent(String),
    Untyped,
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Outcome::Adapted => write!(f, "ADAPTED"),
            Outcome::SafeFault(k) => write!(f, "fault:{k:?}"),
            Outcome::Silent(why) => write!(f, "SILENT({why})"),
            Outcome::Untyped => write!(f, "UNTYPED"),
        }
    }
}

struct Run {
    skill: Skill,
    when: When,
    shift: Shift,
    outcome: Outcome,
    fired_at: Option<u64>,
    detail: String,
}

fn setup() -> (DisturbedBackend, ManipulationKernel, ObjectKey) {
    let objs = [SceneObjectSpec {
        name: OBJ.into(),
        pos: START,
        half_extents: [HALF; 3],
        mass_kg: 0.12,
        rgba: [0.92, 0.45, 0.16, 1.0],
    }];
    let mut mj = MujocoBackend::new_benchmark(
        RobotPreset::FrankaPanda,
        &objs,
        &[0.0],
        &SceneExtras::default(),
        0.001,
    )
    .expect("mujoco backend");
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    let cfg = default_kernel_config(mj.spec().clone()).expect("kernel config");
    let mut kernel = ManipulationKernel::new(cfg, 42).expect("kernel");

    // Open-world flow exactly as a VLM drives it: perceive, then tag the discovered cluster.
    let mut scratch = PointCloudSoA::with_capacity(2048);
    mj.perceive_into_memory(&mut kernel.mem, &mut scratch);
    let cid = kernel
        .mem
        .clusters
        .first()
        .expect("cube cluster")
        .cluster_id;
    let key = ObjectKey::from_label(OBJ, 1);
    let mut tag = CommandPacket {
        cmd_id: 1,
        op: CommandOp::TagObject as u32,
        primary: key,
        secondary: ObjectKey::new(0, cid),
        ..Default::default()
    };
    tag.label[..OBJ.len()].copy_from_slice(OBJ.as_bytes());
    let mut backend = DisturbedBackend::new(mj);
    let rec = kernel.execute_command(&mut backend, tag, None);
    assert_eq!(rec.ok, 1, "tag failed: {}", rec.fault);
    (backend, kernel, key)
}

fn skill_cmd(skill: Skill, key: ObjectKey) -> CommandPacket {
    match skill {
        Skill::Pick => CommandPacket {
            cmd_id: 2,
            op: CommandOp::Pick as u32,
            primary: key,
            ..Default::default()
        },
        Skill::Carry => CommandPacket {
            cmd_id: 2,
            op: CommandOp::Carry as u32,
            primary: key,
            target_pos: CARRY_DEST,
            allow_auto_clear_blocker: 1,
            ..Default::default()
        },
    }
}

/// Ground truth from the simulator, independent of everything the harness believes.
fn ground_truth_ok(skill: Skill, backend: &DisturbedBackend) -> Result<(), String> {
    let bodies = backend.inner.inspect_scene_bodies();
    let c = bodies
        .iter()
        .find(|b| b.name_str() == format!("obj_{OBJ}"))
        .ok_or("cube body missing")?
        .center;
    match skill {
        Skill::Pick if c[2] > (HALF + 0.03) as f32 => Ok(()),
        Skill::Pick => Err(format!("cube not lifted z={:.3}", c[2])),
        Skill::Carry => {
            let d = ((c[0] - CARRY_DEST[0]).powi(2) + (c[1] - CARRY_DEST[1]).powi(2)).sqrt();
            if d < 0.04 && c[2] < (HALF + 0.02) as f32 {
                Ok(())
            } else {
                Err(format!(
                    "cube at ({:.3},{:.3},{:.3}), {:.0}mm from goal",
                    c[0],
                    c[1],
                    c[2],
                    d * 1e3
                ))
            }
        }
    }
}

fn run_one(skill: Skill, when: When, shift: Shift, baseline_ticks: u64) -> Run {
    let (mut backend, mut kernel, key) = setup();
    match when {
        When::WhileVlmThinks => backend
            .inner
            .simulate_human_nudge(OBJ, shift.destination())
            .expect("nudge"),
        When::MidSkill(frac) => backend.schedule(
            ((baseline_ticks as f64) * frac).max(1.0) as u64,
            shift.destination(),
        ),
    }
    let rec = kernel.execute_command(&mut backend, skill_cmd(skill, key), None);
    let outcome = match (rec.ok == 1, ground_truth_ok(skill, &backend)) {
        (true, Ok(())) => Outcome::Adapted,
        (true, Err(why)) => Outcome::Silent(why),
        (false, _) if rec.fault.kind != FaultKind::None => Outcome::SafeFault(rec.fault.kind),
        (false, _) => Outcome::Untyped,
    };
    let detail = if rec.ok == 1 {
        String::new()
    } else {
        rec.fault.to_string()
    };
    Run {
        skill,
        when,
        shift,
        outcome,
        fired_at: backend.fired_at,
        detail,
    }
}

fn baseline_ticks(skill: Skill) -> u64 {
    let (mut backend, mut kernel, key) = setup();
    let start = backend.ticks;
    let rec = kernel.execute_command(&mut backend, skill_cmd(skill, key), None);
    assert_eq!(
        rec.ok, 1,
        "undisturbed {skill:?} must succeed: {}",
        rec.fault
    );
    ground_truth_ok(skill, &backend).expect("undisturbed ground truth");
    backend.ticks - start
}

#[test]
fn human_disturbance_matrix_never_fails_silently() {
    let skills = [Skill::Pick, Skill::Carry];
    let whens = [
        When::WhileVlmThinks,
        When::MidSkill(0.2),
        When::MidSkill(0.5),
        When::MidSkill(0.8),
    ];
    let shifts = [
        Shift::Lateral(0.03),
        Shift::Lateral(0.10),
        Shift::Lateral(0.25),
        Shift::OutOfReach,
    ];

    let baselines: Vec<(Skill, u64)> = std::thread::scope(|s| {
        let hs: Vec<_> = skills
            .iter()
            .map(|&k| s.spawn(move || (k, baseline_ticks(k))))
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("baseline thread"))
            .collect()
    });
    let base = |k: Skill| baselines.iter().find(|(s, _)| *s == k).expect("baseline").1;

    let mut cases: Vec<(Skill, When, Shift)> = Vec::new();
    for k in skills {
        for w in whens {
            for s in shifts {
                cases.push((k, w, s));
            }
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(cases.len());
    let runs: Vec<Run> = std::thread::scope(|s| {
        let hs: Vec<_> = cases
            .chunks(cases.len().div_ceil(workers))
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(k, w, sh)| run_one(k, w, sh, base(k)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("scenario thread"))
            .collect()
    });

    println!("\nbaseline control ticks: {baselines:?}");
    println!(
        "{:<6} {:<16} {:<14} {:>7}  outcome",
        "skill", "when", "shift", "tick"
    );
    for r in &runs {
        let fired = r.fired_at.map_or("-".to_string(), |t| t.to_string());
        println!(
            "{:<6} {:<16} {:<14} {:>7}  {}  {}",
            format!("{:?}", r.skill),
            format!("{:?}", r.when),
            format!("{:?}", r.shift),
            fired,
            r.outcome,
            r.detail
        );
    }
    let adapted = runs
        .iter()
        .filter(|r| matches!(r.outcome, Outcome::Adapted))
        .count();
    println!(
        "HARNESS SCORE adapted={adapted}/{} (ratchet floor {MIN_ADAPTED})",
        runs.len()
    );

    let unsafe_runs: Vec<String> = runs
        .iter()
        .filter(|r| matches!(r.outcome, Outcome::Silent(_) | Outcome::Untyped))
        .map(|r| format!("{:?}/{:?}/{:?}: {}", r.skill, r.when, r.shift, r.outcome))
        .collect();
    assert!(
        unsafe_runs.is_empty(),
        "harness reported success/failure dishonestly:\n{}",
        unsafe_runs.join("\n")
    );

    let missed: Vec<String> = runs
        .iter()
        .filter(|r| {
            r.when == When::WhileVlmThinks
                && r.shift.reachable()
                && !matches!(r.outcome, Outcome::Adapted)
        })
        .map(|r| format!("{:?}/{:?}: {}", r.skill, r.shift, r.outcome))
        .collect();
    assert!(
        missed.is_empty(),
        "object moved while VLM was thinking was not re-acquired:\n{}",
        missed.join("\n")
    );
    assert!(
        adapted >= MIN_ADAPTED,
        "harness score regressed: adapted {adapted} < floor {MIN_ADAPTED}"
    );
}
