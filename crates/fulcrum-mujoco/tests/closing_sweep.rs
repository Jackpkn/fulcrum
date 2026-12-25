//! What the fingers sweep over while they close. A finger that came down outside the wall of a bin once closed on that
//! wall with 60 N: the way down had been checked with open fingers only.

mod common;

use common::context;
use common::disturbed::DisturbedBackend;
use fulcrum_control::skills::SkillContext;
use fulcrum_control::skills::closing::Stand;
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey};
use nalgebra::Vector3;

const AT: [f64; 2] = [0.48, 0.10];
const FAR: [f64; 2] = [0.48, -0.30];
/// Half the sizes of a block that is held across y, and of a wall along x (m).
const BLOCK: [f64; 3] = [0.018, 0.010, 0.030];
const WALL: [f64; 3] = [0.050, 0.002, 0.030];
/// Air between the block and the wall (m). An open finger comes down behind the wall, and the wall is so close that
/// its points go by the name of the block.
const GAP: f64 = 0.008;
const LIMIT_N: f64 = 32.0;

fn body(
    name: &str,
    [x, y]: [f64; 2],
    half: [f64; 3],
    mass_kg: f64,
    rgba: [f32; 4],
) -> SceneObjectSpec {
    SceneObjectSpec {
        name: name.into(),
        pos: [x, y, half[2]],
        half_extents: half,
        mass_kg,
        rgba: rgba.map(Into::into),
        ..Default::default()
    }
}

fn scene(wall_at: [f64; 2]) -> (ManipulationKernel, DisturbedBackend, ObjectKey) {
    let things = [
        body("wanted", AT, BLOCK, 0.08, [0.9, 0.4, 0.1, 1.0]),
        body("wall", wall_at, WALL, 20.0, [0.3, 0.3, 0.3, 1.0]),
    ];
    let robot = RobotPreset::FrankaPanda;
    let extras = SceneExtras::default();
    let mut mj = MujocoBackend::new_benchmark(robot, &things, &[0.0], &extras, 0.001).unwrap();
    mj.set_perception_mode(PerceptionMode::SimOracle);
    let cfg = default_kernel_config(mj.spec().clone()).unwrap();
    let mut kernel = ManipulationKernel::new(cfg, 42).unwrap();
    // What the cameras can tell apart is not the question here.
    // The "human" moves the wall, not the block.
    let mut backend = DisturbedBackend::new(mj, "wall");
    let key = common::tag_nearest(&mut kernel, &mut backend, "wanted", AT);
    (kernel, backend, key)
}

fn pick(kernel: &mut ManipulationKernel, backend: &mut DisturbedBackend, key: ObjectKey) -> bool {
    let cmd = CommandPacket {
        cmd_id: 2,
        op: CommandOp::Pick as u32,
        primary: key,
        ..Default::default()
    };
    let done = kernel.execute_command(backend, cmd, None);
    let high = common::body_center(&backend.inner, "wanted")[2];
    println!(
        "ok {} fault {}, {:.1} N on {}, block at {high:.3} m",
        done.ok, done.fault, backend.pressed_n, backend.pressed_on
    );
    assert_eq!(done.ok == 1, high > 0.06, "it says what is true");
    done.ok == 1
}

fn beside() -> [f64; 2] {
    [AT[0], AT[1] + BLOCK[1] + GAP + WALL[1]]
}

#[test]
fn a_block_beside_a_wall_is_held_without_closing_on_the_wall() {
    let (mut kernel, mut backend, key) = scene(beside());
    assert!(pick(&mut kernel, &mut backend, key), "another grip is free");
    assert!(
        !backend.pressed_on.contains("wall"),
        "{} N",
        backend.pressed_n
    );
    assert!(backend.pressed_n < LIMIT_N, "{} N", backend.pressed_n);
}

/// Nothing was there when the grip was chosen.
#[test]
fn fingers_that_meet_something_after_all_stop_within_the_limit() {
    let (mut kernel, mut backend, key) = scene(FAR);
    let [x, y] = beside();
    backend.take_at_grip([x, y, WALL[2]]);
    pick(&mut kernel, &mut backend, key);
    assert!(backend.fired_at.is_some());
    assert!(backend.pressed_n < LIMIT_N, "{} N", backend.pressed_n);
}

/// One finger meets a wall that stands firm, the other one nothing.
#[test]
fn the_hand_gives_way_to_what_one_finger_meets() {
    let (mut kernel, mut backend, _) = scene(FAR);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    let [x, y] = FAR;
    // The wall lies 20 mm beside the middle of the hand.
    go_down(&mut ctx, &mut backend, [x, y - 0.020]);
    let stand = Stand::here(&backend);
    let ended = ctx.move_jaws(&mut backend, 0.004, stand, &[]);
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    let aside_mm = 1e3 * (hand.y - (y - 0.020)).abs();
    println!(
        "{ended:?}, {:.1} N, hand {aside_mm:.1} mm aside",
        backend.pressed_n
    );
    assert!(aside_mm > 10.0, "{aside_mm} mm");
    assert!(backend.pressed_n < 0.5 * LIMIT_N, "{} N", backend.pressed_n);
}

/// Down to a place near the wall, which the fingers may touch.
fn go_down(ctx: &mut SkillContext<'_>, backend: &mut DisturbedBackend, [x, y]: [f64; 2]) {
    let known = ctx.mem.objects.active_slots().iter().map(|s| s.key);
    let known: Vec<_> = known.collect();
    let rot = SkillContext::top_down_rot();
    for z in [0.16, 0.045] {
        let at = Vector3::new(x, y, z);
        let path = ctx.plan_verified_to_pose(backend, at, rot, ObjectKey::EMPTY, &known);
        ctx.execute_verified_path(
            backend,
            &path.unwrap().0,
            0.08,
            &known,
            None,
            false,
            LIMIT_N,
        )
        .unwrap();
    }
}

/// The arm still moves when the fingers start to close. With a soft hold the hand sank by a centimetre meanwhile.
#[test]
fn the_hand_does_not_sink_while_it_closes() {
    let (mut kernel, mut backend, _) = scene(FAR);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    go_down(&mut ctx, &mut backend, [AT[0], -0.10]);
    let height = |b: &DisturbedBackend| b.forward_kinematics(&b.state().q).ee_pos.z;
    let before = height(&backend);
    let stand = Stand::here(&backend);
    ctx.move_jaws(&mut backend, 0.02, stand, &[]).unwrap();
    let sank = before - height(&backend);
    println!("sank by {:.1} mm", 1e3 * sank);
    assert!(sank < 0.003, "{sank} m");
}

/// A can on a belt moved on while the fingers closed, and was squeezed out behind them.
#[test]
fn the_hand_goes_along_with_a_thing_that_moves() {
    let (mut kernel, mut backend, _) = scene(FAR);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    go_down(&mut ctx, &mut backend, [AT[0], -0.10]);
    let hand = |b: &DisturbedBackend| b.forward_kinematics(&b.state().q).ee_pos;
    let (before, from_ms) = (hand(&backend), backend.ticks);
    let belt = Stand {
        speed: Vector3::new(0.0, -0.03, 0.0),
        ..Stand::here(&backend)
    };
    ctx.move_jaws(&mut backend, 0.02, belt, &[]).unwrap();
    let time_s = 1e-3 * (backend.ticks - from_ms) as f64;
    let behind = (hand(&backend) - before - belt.speed * time_s).norm();
    println!("{:.1} mm behind after {time_s:.2} s", 1e3 * behind);
    assert!(behind < 0.003, "{behind} m");
}
