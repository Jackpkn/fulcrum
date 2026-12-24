//! A cube with neighbours on all four sides, closer than the distance the robot usually keeps. It must be taken out,
//! or put in, with fingers that brush the neighbours at most gently.

mod common;

use common::disturbed::DisturbedBackend;
use fulcrum_control::skills::pick::execute_pick_with_rot;
use fulcrum_control::skills::{SkillContext, TraceRecorder};
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, GraspMode, ObjectKey};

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
    let extras = SceneExtras::default();
    let robot = RobotPreset::FrankaPanda;
    let mut mj = MujocoBackend::new_benchmark(robot, &things, &[0.0], &extras, 0.001).unwrap();
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    let cfg = default_kernel_config(mj.spec().clone()).unwrap();
    let mut kernel = ManipulationKernel::new(cfg, 42).unwrap();
    let mut backend = DisturbedBackend::new(mj, "wanted");
    let key = common::tag_nearest(&mut kernel, &mut backend, "wanted", from);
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

/// The leave to brush against things ends with the pick that needed it, whoever asked for that pick.
#[test]
fn a_pick_among_neighbours_leaves_no_touch_mode_behind() {
    let (mut kernel, mut backend, key) = scene(MIDDLE);
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let mut ctx = SkillContext {
        trace: TraceRecorder::with_capacity(backend.state().timestamp_ns),
        cfg: &kernel.cfg,
        mem: &mut kernel.mem,
        planner: &mut kernel.planner,
        verifier: &mut kernel.verifier,
        observer: &mut kernel.observer,
        shm: None,
        cmd_id: 2,
        held: None,
        pushed: None,
        touch: None,
        hangs_m: 0.0,
        felt: Vec::new(),
        peak_force_n: 0.0,
        min_clearance_m: f32::MAX,
        cloud_scratch: &mut cloud,
    };
    let rot = SkillContext::top_down_rot();
    let picked = execute_pick_with_rot(&mut ctx, &mut backend, key, GraspMode::TopPinch, rot, true);
    assert!(picked.is_ok(), "{:?}", picked.err());
    assert!(!ctx.felt.is_empty(), "the pick did not need the touch mode");
    assert_eq!(ctx.touch, None);
}
