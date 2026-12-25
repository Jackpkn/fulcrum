//! Somebody takes the thing out of the hand while it is being carried. The robot must notice at once, not after it
//! has finished its motion, and either bring the thing to its place after all or say that it could not.

mod common;

use common::disturbed::DisturbedBackend;
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey};

const THING: &str = "cube";
const START: [f64; 3] = [0.46, -0.10, 0.024];
const GOAL: [f32; 3] = [0.40, 0.18, 0.024];
const TICK_MS: f64 = 1.0;
/// Fingers closing on nothing, plus the time the arm needs to stop.
const NOTICED_WITHIN_MS: f64 = 400.0;
/// Shares of an undisturbed carry at which the thing is in the air.
const WHEN: [f64; 5] = [0.48, 0.52, 0.56, 0.60, 0.64];
/// Shares at which it is gripped, being picked up, or on its way to the goal, not let go yet.
const UNTIL_PLACED: [f64; 6] = [0.48, 0.52, 0.56, 0.60, 0.64, 0.68];
/// Higher than this its underside is clear of the table.
const IN_THE_AIR_M: f32 = 0.04;
const PUT_AT: [[f64; 3]; 2] = [[0.46, -0.20, 0.024], [0.52, 0.02, 0.024]];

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

/// Returns whether the robot claims success and whether that is true.
fn carry(b: &mut DisturbedBackend, k: &mut ManipulationKernel, key: ObjectKey) -> (bool, bool) {
    let cmd = CommandPacket {
        cmd_id: 2,
        op: CommandOp::Carry as u32,
        primary: key,
        target_pos: GOAL,
        ..Default::default()
    };
    let claimed = k.execute_command(b, cmd, None).ok == 1;
    let at = common::body_center(&b.inner, THING);
    let there = (at[0] - GOAL[0]).hypot(at[1] - GOAL[1]) < 0.04 && at[2] < GOAL[2] + 0.02;
    (claimed, there)
}

#[test]
fn a_thing_taken_out_of_the_hand_is_missed_at_once() {
    let (mut b, mut k, key) = setup();
    let from = b.ticks;
    assert_eq!(carry(&mut b, &mut k, key), (true, true), "undisturbed");
    let whole = (b.ticks - from) as f64;

    let cases: Vec<_> = WHEN
        .into_iter()
        .flat_map(|w| PUT_AT.map(|p| (w, p)))
        .collect();
    let runs: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = cases
            .iter()
            .map(|&(w, p)| {
                s.spawn(move || {
                    let (mut b, mut k, key) = setup();
                    b.schedule((whole * w) as u64, p);
                    let end = carry(&mut b, &mut k, key);
                    let fired = b.fired_at.expect("taken during the carry");
                    let ms = b.let_go_at.map(|t| (t - fired) as f64 * TICK_MS);
                    (w, p, b.height_m, ms, end, b.state().timestamp_ns)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("run")).collect()
    });
    for (w, p, high, ms, (claimed, there), t) in &runs {
        println!(
            "taken at {w:.2} from {high:.3} m to {p:?}: noticed after {ms:?} ms, claimed {claimed}, there {there}, {:.1} s",
            *t as f64 * 1e-9
        );
    }
    let runs: Vec<_> = runs.into_iter().filter(|r| r.2 > IN_THE_AIR_M).collect();
    assert!(
        runs.len() >= 6,
        "only {} were taken out of the hand",
        runs.len()
    );
    for (_, _, _, ms, (claimed, there), _) in &runs {
        assert!(!claimed || *there, "claimed without having it there");
        assert!(
            ms.is_some_and(|ms| ms < NOTICED_WITHIN_MS),
            "carried on: {ms:?} ms"
        );
    }
    let recovered = runs.iter().filter(|r| r.4.1).count();
    assert_eq!(recovered, runs.len(), "not all were brought back");
}

/// A can slipped out of the fingers on the wall of its box and fell in. It was taken out again and brought back, which
/// took 25 s, while the other things passed by.
#[test]
fn a_thing_that_fell_where_it_belongs_is_left_there() {
    let (mut b, mut k, key) = setup();
    let from = b.ticks;
    assert_eq!(carry(&mut b, &mut k, key), (true, true), "undisturbed");
    let whole = (b.ticks - from) as f64;
    for when in UNTIL_PLACED {
        let (mut b, mut k, key) = setup();
        b.schedule((whole * when) as u64, GOAL.map(f64::from));
        assert_eq!(carry(&mut b, &mut k, key), (true, true), "lost at {when}");
        let after = b.ticks - b.fired_at.expect("taken during the carry");
        println!("lost at {when}: done {after} ticks later");
        assert!((after as f64) < 0.5 * whole, "carried again: {after} ticks");
    }
}
