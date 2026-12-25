//! Somebody takes the thing away just when the robot has put it down. What the robot believes then is a moment old:
//! before it says that the work is done it must look once more, and bring the thing back. And while somebody holds the
//! thing, the robot waits for it instead of giving up.

mod common;

use common::disturbed::DisturbedBackend;
use fulcrum_control::task::{Event, Goal, Policy, Step, TaskRunner};
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_types::{CommandOp, ObjectKey};

const THING: &str = "cube";
const START: [f64; 3] = [0.46, -0.10, 0.024];
const GOAL: [f32; 3] = [0.40, 0.18, 0.024];
const PUT_AT: [f64; 3] = [0.52, 0.02, 0.024];
/// Where nobody can see it, and how long it stays there (ticks).
const AWAY: [f64; 3] = [3.0, 3.0, 0.024];
const AWAY_TICKS: u64 = 6_000;
const NS_PER_TICK: u64 = 1_000_000;
/// When the thing is taken, in ticks after the step counted as done: people wait until the hand is out of the way.
const LATER: [i64; 4] = [-100, -1, 60, 200];

fn setup() -> (DisturbedBackend, ManipulationKernel, ObjectKey) {
    let things = [SceneObjectSpec {
        name: THING.into(),
        pos: START,
        half_extents: [0.024; 3],
        mass_kg: 0.12,
        rgba: [0.92, 0.45, 0.16, 1.0],
        ..Default::default()
    }];
    let mut mj = MujocoBackend::new_benchmark(
        RobotPreset::FrankaPanda,
        &things,
        &[0.0],
        &SceneExtras::default(),
        0.001,
    )
    .expect("simulator");
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    let cfg = default_kernel_config(mj.spec().clone()).expect("config");
    let mut kernel = ManipulationKernel::new(cfg, 42).expect("kernel");
    let mut backend = DisturbedBackend::new(mj, THING);
    let key = common::tag_nearest(&mut kernel, &mut backend, THING, [START[0], START[1]]);
    (backend, kernel, key)
}

/// Returns whether the robot claims success, whether that is true, and the tick at which the step counted as done.
fn run(b: &mut DisturbedBackend, k: &mut ManipulationKernel, key: ObjectKey) -> (bool, bool, u64) {
    let step = Step {
        op: CommandOp::Carry,
        object: key,
        goal: Goal::At(GOAL),
    };
    let from = b.state().timestamp_ns;
    let mut done = 0;
    let report = TaskRunner::new(k, Policy::CheckAndRepair).run(b, &[step], &mut |t, e| {
        if matches!(e, Event::Done { .. }) {
            done = (t - from) / NS_PER_TICK;
        }
    });
    let at = common::body_center(&b.inner, THING);
    let there = (at[0] - GOAL[0]).hypot(at[1] - GOAL[1]) < 0.04 && at[2] < GOAL[2] + 0.02;
    (report.finished, there, done)
}

#[test]
fn a_thing_taken_away_at_the_last_moment_is_brought_back() {
    let (mut b, mut k, key) = setup();
    let (claimed, there, done) = run(&mut b, &mut k, key);
    assert!(claimed && there, "undisturbed");

    let runs: Vec<_> = std::thread::scope(|s| {
        let taken = |later: i64| {
            let (mut b, mut k, key) = setup();
            b.schedule(done.saturating_add_signed(later), PUT_AT);
            let (claimed, there, _) = run(&mut b, &mut k, key);
            (later, claimed, there, b.fired_at.is_some())
        };
        let hs: Vec<_> = LATER.map(|e| s.spawn(move || taken(e))).into();
        hs.into_iter().map(|h| h.join().expect("run")).collect()
    });
    for (later, claimed, there, taken) in runs {
        assert!(taken, "{later} ms after: the robot had stopped looking");
        assert!(
            claimed && there,
            "{later} ms after: claimed {claimed}, there {there}"
        );
    }
}

#[test]
fn a_thing_that_somebody_holds_for_a_while_is_waited_for() {
    let (mut b, mut k, key) = setup();
    b.inner.simulate_human_nudge(THING, AWAY).expect("nudge");
    b.schedule(AWAY_TICKS, PUT_AT);
    let (claimed, there, _) = run(&mut b, &mut k, key);
    assert!(claimed && there, "claimed {claimed}, there {there}");
}
