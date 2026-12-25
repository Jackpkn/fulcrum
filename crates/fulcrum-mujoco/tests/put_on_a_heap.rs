//! A person puts a thing on top of others. Depth shows one tall body, and an equal thing lies elsewhere all the time.
//! The robot must find its thing on the heap, by colour and size, and must not take the other one for it.

mod common;

use common::{body_center, tag_nearest};
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    CameraImage, MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec,
    default_kernel_config,
};

const BLOCK: [f64; 3] = [0.030, 0.022, 0.020];
const PURPLE: [f32; 4] = [0.70, 0.35, 0.80, 1.0];
const START: [f64; 3] = [0.40, -0.18, 0.020];
const LOWER: [f64; 3] = [0.50, 0.10, 0.026];
const BASE: [f64; 3] = [0.61, 0.10, 0.022];
const RED: [f32; 4] = [0.9, 0.24, 0.2, 1.0];
const LOOK_S: f64 = 0.1;

fn block(name: &str, pos: [f64; 3], half_extents: [f64; 3], rgba: [f32; 4]) -> SceneObjectSpec {
    SceneObjectSpec {
        name: name.into(),
        pos,
        half_extents,
        mass_kg: 0.12,
        rgba,
        ..Default::default()
    }
}

/// Name the block at `START`, put it at each of `places`, and return where it is believed and where it is.
fn followed(others: &[SceneObjectSpec], places: &[[f64; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut things = vec![block("wanted", START, BLOCK, PURPLE)];
    things.extend_from_slice(others);
    let extras = SceneExtras::default();
    let mut mj =
        MujocoBackend::new_benchmark(RobotPreset::FrankaPanda, &things, &[0.0], &extras, 0.001)
            .expect("simulator");
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    mj.set_camera_image(CameraImage {
        width: 320,
        height: 240,
        colour: true,
    });
    let cfg = default_kernel_config(mj.spec().clone()).expect("config");
    let mut kernel = ManipulationKernel::new(cfg, 42).expect("kernel");
    let key = tag_nearest(&mut kernel, &mut mj, "wanted", [START[0], START[1]]);
    let rest = mj.state().q;
    let mut look = |mj: &mut MujocoBackend, times: u32| {
        (0..times).for_each(|_| kernel.wait_at(mj, &rest, LOOK_S));
        kernel.mem.objects.get(key).expect("named").pos_world
    };
    let mut at = look(&mut mj, 10);
    for place in places {
        mj.simulate_human_nudge("wanted", *place).expect("nudge");
        at = look(&mut mj, 15);
    }
    (at, body_center(&mj, "wanted"))
}

fn assert_found((at, truth): ([f32; 3], [f32; 3])) {
    let far = (0..3).map(|k| (at[k] - truth[k]).powi(2));
    let far = far.sum::<f32>().sqrt();
    assert!(far < 0.015, "believed at {at:?}, is at {truth:?}");
}

/// Lying on `lower`.
fn on(lower: [f64; 3]) -> [f64; 3] {
    [lower[0], lower[1], 2.0 * lower[2] + BLOCK[2] + 0.001]
}

#[test]
fn a_block_put_on_another_one_is_found_there() {
    let others = [
        block("equal", [0.62, -0.15, 0.020], BLOCK, PURPLE),
        block("lower", LOWER, [0.032, 0.026, 0.026], RED),
    ];
    assert_found(followed(&others, &[on(LOWER)]));
}

/// Bins 711, 714 and 717: a person took the wanted thing off a heap, and its name stayed with what lay below.
#[test]
fn what_lay_below_does_not_get_the_name() {
    let brown = [0.55, 0.40, 0.30, 1.0];
    let others = [
        block("lower", LOWER, [0.032, 0.026, 0.026], RED),
        block("base", BASE, [0.030, 0.030, 0.022], brown),
    ];
    assert_found(followed(&others, &[on(LOWER), on(BASE)]));
}

/// Bin 722: an equal thing lay on the heap all the time, where nothing shows by itself. A person took the wanted one, and
/// the robot carried the other.
#[test]
fn an_equal_thing_on_the_heap_does_not_get_the_name() {
    const AWAY: [f64; 3] = [3.0, 3.0, 0.02];
    let lower = [LOWER[0], LOWER[1], 0.045];
    let others = [
        block("lower", lower, [0.030, 0.022, 0.045], RED),
        block("equal", on(lower), BLOCK, PURPLE),
    ];
    let (at, _) = followed(&others, &[AWAY]);
    let far = (at[0] - LOWER[0] as f32).hypot(at[1] - LOWER[1] as f32);
    assert!(far > 0.05, "believed at {at:?}");
}
