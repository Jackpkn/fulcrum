//! A cube with neighbours on all four sides, closer than the distance the robot usually keeps. It must be taken out,
//! or put in, with fingers that brush the neighbours at most gently.

mod common;

use common::context;
use common::disturbed::DisturbedBackend;
use fulcrum_control::skills::pick::execute_pick_with_rot;
use fulcrum_control::skills::touching::go_near;
use fulcrum_control::skills::{SkillContext, rotate_around_axis};
use fulcrum_control::{ManipulationKernel, RobotBackend, TouchZone};
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, GraspMode, ObjectKey};
use nalgebra::Vector3;

const HALF: f64 = 0.022;
const MIDDLE: [f64; 2] = [0.48, 0.10];
const FREE: [f64; 2] = [0.46, -0.20];
/// From the middle to a neighbour's middle: 4 mm of air beside an open finger.
const AWAY: f64 = 0.076;
/// Neighbours may be brushed, not shoved away (m).
const PUSHED_M: f32 = 0.025;

fn cube(name: &str, [x, y]: [f64; 2]) -> SceneObjectSpec {
    SceneObjectSpec {
        name: name.into(),
        pos: [x, y, HALF],
        half_extents: [HALF; 3],
        mass_kg: 0.12,
        rgba: [0.92, 0.45, 0.16, 1.0],
        ..Default::default()
    }
}

const AROUND: [[f64; 2]; 4] = [
    [MIDDLE[0] + AWAY, MIDDLE[1]],
    [MIDDLE[0] - AWAY, MIDDLE[1]],
    [MIDDLE[0], MIDDLE[1] + AWAY],
    [MIDDLE[0], MIDDLE[1] - AWAY],
];

/// The wanted cube at `from`, its neighbours round the middle, and a robot that knows which one is wanted.
fn scene(from: [f64; 2]) -> (ManipulationKernel, DisturbedBackend, ObjectKey) {
    let mut things = vec![cube("wanted", from)];
    for (i, at) in AROUND.iter().enumerate() {
        things.push(cube(&format!("next_{i}"), *at));
    }
    scene_of(&things, from)
}

fn scene_of(
    things: &[SceneObjectSpec],
    wanted_at: [f64; 2],
) -> (ManipulationKernel, DisturbedBackend, ObjectKey) {
    let extras = SceneExtras::default();
    let robot = RobotPreset::FrankaPanda;
    let mut mj = MujocoBackend::new_benchmark(robot, things, &[0.0], &extras, 0.001).unwrap();
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    let cfg = default_kernel_config(mj.spec().clone()).unwrap();
    let mut kernel = ManipulationKernel::new(cfg, 42).unwrap();
    let mut backend = DisturbedBackend::new(mj, "wanted");
    let key = common::tag_nearest(&mut kernel, &mut backend, "wanted", wanted_at);
    (kernel, backend, key)
}

/// Carry the cube from one place to the other. Returns how far the worst neighbour moved.
fn carry(from: [f64; 2], to: [f64; 2]) -> f32 {
    let (mut kernel, mut backend, key) = scene(from);
    let limit_n = kernel.cfg.safety.default_force_limit_n;
    let cmd = CommandPacket {
        cmd_id: 2,
        op: CommandOp::Carry as u32,
        primary: key,
        target_pos: [to[0] as f32, to[1] as f32, HALF as f32],
        ..Default::default()
    };
    let done = kernel.execute_command(&mut backend, cmd, None);
    assert_eq!(done.ok, 1, "{}", done.fault);
    let end = common::body_center(&backend.inner, "wanted");
    let off = (end[0] - to[0] as f32).hypot(end[1] - to[1] as f32);
    assert!(off < 0.025, "{off} from its place");
    println!("pressed with {:.1} N at most", backend.pressed_n);
    assert!(backend.pressed_n < limit_n, "{} N", backend.pressed_n);
    AROUND
        .iter()
        .enumerate()
        .map(|(i, at)| {
            let now = common::body_center(&backend.inner, &format!("next_{i}"));
            (now[0] - at[0] as f32).hypot(now[1] - at[1] as f32)
        })
        .fold(0.0, f32::max)
}

#[test]
fn a_cube_is_taken_from_between_its_neighbours() {
    let moved = carry(MIDDLE, FREE);
    assert!(moved < PUSHED_M, "a neighbour was pushed {moved} m");
}

#[test]
fn a_cube_is_put_between_its_neighbours() {
    let moved = carry(FREE, MIDDLE);
    assert!(moved < PUSHED_M, "a neighbour was pushed {moved} m");
}

/// With a millimetre of air there is no room for the bow that a straight line of joint angles makes in space.
#[test]
fn the_hand_goes_down_in_a_straight_line_where_there_is_no_room() {
    let (mut kernel, mut backend, key) = scene(MIDDLE);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), 0.6);
    let [x, y] = MIDDLE;
    let above = Vector3::new(x, y, 0.16);
    let path = ctx.plan_verified_to_pose(&backend, above, rot, key, &[key]);
    ctx.execute_verified_path(
        &mut backend,
        &path.unwrap().0,
        0.08,
        &[key],
        None,
        false,
        32.0,
    )
    .unwrap();
    ctx.touch = Some(TouchZone {
        at: [x as f32, y as f32],
        reach_m: 0.16,
        room_m: 0.0,
    });
    let goal = Vector3::new(x, y, 0.045);
    let rot = SkillContext::top_down_rot();
    let start = backend.forward_kinematics(&backend.state().q).ee_pos;
    let bow = |path: &[Vec<f64>]| {
        let along = (goal - start).normalize();
        path.windows(2)
            .flat_map(|w| (0..=20).map(move |k| (w, f64::from(k) / 20.0)))
            .map(|(w, u)| {
                let q: Vec<f64> = w[0]
                    .iter()
                    .zip(&w[1])
                    .map(|(a, b)| a + (b - a) * u)
                    .collect();
                let d = backend.forward_kinematics(&q).ee_pos - start;
                (d - along * d.dot(&along)).norm()
            })
            .fold(0.0, f64::max)
    };
    let usual = ctx.plan_verified_to_pose(&backend, goal, rot, key, &[key]);
    let straight = ctx.plan_straight(&backend, goal, rot, &[key]).unwrap();
    println!("bow usual {:.1} mm", 1e3 * bow(&usual.unwrap().0));
    println!("bow straight {:.1} mm", 1e3 * bow(&straight));
    assert!(bow(&straight) < 0.001, "{} m", bow(&straight));
}

/// The roomiest grasp lies beside the middle of a thing whose neighbours stand unevenly.
#[test]
fn the_hand_closes_where_there_is_room_and_not_at_the_middle() {
    let mut things = vec![cube("wanted", MIDDLE)];
    for (i, [x, y]) in AROUND.iter().enumerate() {
        things.push(cube(&format!("next_{i}"), [x + 0.009, y + 0.009]));
    }
    let (mut kernel, mut backend, key) = scene_of(&things, MIDDLE);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    let rot = SkillContext::top_down_rot();
    let picked = execute_pick_with_rot(&mut ctx, &mut backend, key, GraspMode::TopPinch, rot, true);
    let chosen = ctx.felt.first().expect("it needs the touch mode").at;
    let lowest = backend.track.iter().min_by(|a, b| a.z.total_cmp(&b.z));
    let off = lowest.unwrap() - chosen;
    let shift = (chosen.x - MIDDLE[0]).hypot(chosen.y - MIDDLE[1]);
    println!(
        "shift {:.1} mm, off {:.1} mm",
        1e3 * shift,
        1e3 * off.xy().norm()
    );
    assert!(shift > 0.005, "the scene does not ask for a shifted grasp");
    assert!(off.xy().norm() < 0.004, "{off:?}");
    assert!(picked.is_ok(), "{:?}", picked.err());
}

/// The fingers closed on nothing. The hand is still between the neighbours and must not leave at full speed: that
/// once threw a finger against the wall of a bin with 138 N.
#[test]
fn after_an_empty_grip_the_hand_leaves_as_gently_as_it_came() {
    let (mut kernel, mut backend, key) = scene(MIDDLE);
    // The tips are below the tops of the neighbours.
    backend.low_at = [MIDDLE[0], MIDDLE[1], 2.0 * HALF + 0.015];
    backend.take_at_grip([FREE[0], FREE[1], HALF]);
    let cmd = CommandPacket {
        cmd_id: 2,
        op: CommandOp::Pick as u32,
        primary: key,
        ..Default::default()
    };
    kernel.execute_command(&mut backend, cmd, None);
    assert!(backend.fired_at.is_some());
    println!("{:.3} m/s, {:.1} N", backend.fastest_low, backend.pressed_n);
    assert!(backend.fastest_low > 0.0);
    assert!(backend.fastest_low < 0.07, "{} m/s", backend.fastest_low);
    assert!(backend.pressed_n < 32.0, "{} N", backend.pressed_n);
}

/// Slow must not mean weak: at 2 cm/s the hand once pulled with 2.5 N and could not lift 250 g.
#[test]
fn a_heavy_cube_is_lifted_from_between_its_neighbours() {
    let mut things = vec![cube("wanted", MIDDLE)];
    things[0].mass_kg = 0.40;
    for (i, at) in AROUND.iter().enumerate() {
        things.push(cube(&format!("next_{i}"), *at));
    }
    let (mut kernel, mut backend, key) = scene_of(&things, MIDDLE);
    let cmd = CommandPacket {
        cmd_id: 2,
        op: CommandOp::Pick as u32,
        primary: key,
        ..Default::default()
    };
    let done = kernel.execute_command(&mut backend, cmd, None);
    println!("heavy: pressed with {:.1} N at most", backend.pressed_n);
    assert_eq!(done.ok, 1, "{}", done.fault);
    assert!(common::body_center(&backend.inner, "wanted")[2] > 0.06);
    assert!(backend.pressed_n < 32.0, "{} N", backend.pressed_n);
}

/// Between the neighbours the hand moves slowly, but not on all its way up above them.
#[test]
fn the_hand_backs_out_gently_and_then_goes_on_as_usual() {
    let (mut kernel, mut backend, key) = scene(MIDDLE);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    let [x, y] = MIDDLE;
    let zone = TouchZone {
        at: [x as f32, y as f32],
        reach_m: 0.16,
        room_m: 0.0,
    };
    let rot = SkillContext::top_down_rot();
    for (height, touch) in [(0.16, None), (0.045, Some(zone))] {
        ctx.touch = touch;
        let at = Vector3::new(x, y, height);
        let path = ctx.plan_verified_to_pose(&backend, at, rot, key, &[key]);
        let path = path.unwrap().0;
        ctx.execute_verified_path(&mut backend, &path, 0.08, &[key], None, false, 32.0)
            .unwrap();
    }
    let start_ns = backend.state().timestamp_ns;
    ctx.back_out(&mut backend, &[key]).unwrap();
    let took_s = (backend.state().timestamp_ns - start_ns) as f64 * 1e-9;
    let up = backend.forward_kinematics(&backend.state().q).ee_pos.z;
    println!(
        "up to {up:.3} m in {took_s:.1} s, {:.1} N",
        backend.pressed_n
    );
    assert!(up > 0.18, "{up} m");
    assert!(took_s < 10.0, "{took_s} s");
    assert_eq!(ctx.touch, None);
    assert!(backend.pressed_n < 8.0, "{} N", backend.pressed_n);
}

/// The leave to brush against things ends with the pick that needed it, whoever asked for that pick.
#[test]
fn a_pick_among_neighbours_leaves_no_touch_mode_behind() {
    let (mut kernel, mut backend, key) = scene(MIDDLE);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    let rot = SkillContext::top_down_rot();
    let picked = execute_pick_with_rot(&mut ctx, &mut backend, key, GraspMode::TopPinch, rot, true);
    assert!(picked.is_ok(), "{:?}", picked.err());
    assert!(!ctx.felt.is_empty(), "the pick did not need the touch mode");
    assert_eq!(ctx.touch, None);
}

/// The hand once crept 12 cm down and up again between two things of which only the last 4 cm were narrow.
#[test]
fn the_hand_feels_its_way_only_from_just_above_the_neighbours() {
    let (mut kernel, mut backend, _) = scene(MIDDLE);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = context(&mut kernel, &backend, &mut cloud);
    let [x, y] = MIDDLE;
    let above = 0.20;
    let zone = TouchZone {
        at: [x as f32, y as f32],
        reach_m: 0.16,
        room_m: 0.0,
    };
    let rot = SkillContext::top_down_rot();
    let goal = Vector3::new(x, y, 0.033);
    let start = Vector3::new(x, y, above);
    let (path, _) = ctx
        .plan_verified_to_pose(&backend, start, rot, ObjectKey::EMPTY, &[])
        .unwrap();
    ctx.execute_verified_path(&mut backend, &path, 0.08, &[], None, false, 32.0)
        .unwrap();
    ctx.touch = Some(zone);
    let start_ns = backend.state().timestamp_ns;
    go_near(&mut ctx, &mut backend, goal, above, rot, 0.08).unwrap();
    let took_s = (backend.state().timestamp_ns - start_ns) as f64 * 1e-9;
    let left = backend.forward_kinematics(&backend.state().q).ee_pos.z - goal.z;
    println!("{left:.3} m left after {took_s:.1} s");
    assert!((0.01..0.09).contains(&left), "{left} m left");
    assert!(took_s < 2.0, "{took_s} s");
    assert_eq!(ctx.touch, Some(zone), "the rest of the way is felt");
    assert!(backend.pressed_n < 2.0, "{} N", backend.pressed_n);
}
