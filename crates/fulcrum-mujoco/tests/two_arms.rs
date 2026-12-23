//! The helper arm must give way when the working arm comes at it. Gaps are true mesh distances.

use fulcrum_control::backend::solve_pose_ik;
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    HelperSetup, MujocoBackend, ObjectShape, PerceptionMode, SceneExtras, SceneObjectSpec,
    default_kernel_config,
};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::MaterialClass;
use nalgebra::{Matrix3, Vector3};

const SAFE_GAP_M: f64 = 0.04;

/// A block on the table, 5 cm wide and twice `half_z` tall.
fn block(half_z: f64) -> SceneObjectSpec {
    SceneObjectSpec {
        name: "cube".into(),
        pos: [0.45, 0.0, half_z],
        half_extents: [0.025, 0.025, half_z],
        mass_kg: 0.1,
        rgba: [0.9, 0.2, 0.2, 1.0],
        shape: ObjectShape::Box,
        com_offset: [0.0; 3],
    }
}

fn scene(gives_way: bool, half_z: f64) -> MujocoBackend {
    let mut eyes = vec![[0.50, 0.70, 0.52]];
    for x in [0.30, 0.42, 0.54, 0.66] {
        for y in [0.66, 0.74] {
            eyes.extend([0.42, 0.50, 0.60].map(|z| [x, y, z]));
        }
    }
    let setup = HelperSetup {
        base: [0.50, 1.12],
        base_yaw_rad: -std::f64::consts::FRAC_PI_2,
        eyes,
        look_at: [0.48, 0.0, 0.03],
        follow: true,
        gives_way,
        calibration_error: ([0.0; 3], [0.0; 3]),
    };
    let extras = SceneExtras::default();
    let mut mj = MujocoBackend::new_with_helper(&[block(half_z)], &[0.0], &extras, 0.001, setup)
        .expect("two arms");
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    mj
}

/// Swing the working arm by its joints to `goal` at `rad_s`, whatever is in the way.
fn swing(mj: &mut MujocoBackend, goal: &[f64], rad_s: f64) -> f64 {
    let from = mj.state().q;
    let far = from
        .iter()
        .zip(goal)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let steps = (far / rad_s * 1000.0) as usize;
    for k in 0..steps + 500 {
        let s = (k as f64 / steps as f64).min(1.0);
        let (st, _, _, bias) = mj.live_kin_and_dyn();
        let tau: Vec<f64> = (0..7)
            .map(|j| {
                let want = from[j] + (goal[j] - from[j]) * s;
                let (kp, kd) = if j < 4 { (600.0, 50.0) } else { (80.0, 6.0) };
                kp * (want - st.q[j]) - kd * st.qdot[j] + bias[j]
            })
            .collect();
        mj.step_torque(&tau, 0.0);
    }
    mj.helper_audit().expect("helper").min_gap_m
}

/// Points on the helper's hand and forearm at its first view, reached with the working hand level.
const AT_HELPER: [[f64; 3]; 4] = [
    [0.50, 0.66, 0.44],
    [0.46, 0.68, 0.52],
    [0.54, 0.64, 0.58],
    [0.42, 0.70, 0.48],
];

/// Joint angles that put the working hand at `tip`, pointing away from its own base.
fn reach(mj: &MujocoBackend, tip: [f64; 3]) -> Vec<f64> {
    let tip = Vector3::from(tip);
    let z = Vector3::new(tip.x, tip.y, 0.0).normalize();
    let yaw = z.y.atan2(z.x);
    // Any turn of the hand about its own axis will do; keep the closest solution.
    let (q, off) = (0..8)
        .map(|k| {
            let (s, c) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
            let side = z.cross(&Vector3::z());
            let x = side * c + Vector3::z() * s;
            let rot = Matrix3::from_columns(&[x, z.cross(&x), z]);
            let seed = [yaw, 0.7, 0.0, -1.0, 0.0, 3.2, 0.0];
            let (q, off, _) = solve_pose_ik(mj, &seed, &tip, &rot, 400);
            (q, off)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("eight tries");
    assert!(off < 0.03, "attack pose misses by {:.0} mm", 1e3 * off);
    q
}

#[test]
fn the_helper_gives_way_to_an_arm_that_comes_at_it() {
    let mut crashed = 0;
    for tip in AT_HELPER {
        let goal = &reach(&scene(false, 0.025), tip);
        for speed in [0.5, 1.0, 1.5] {
            let mut mj = scene(true, 0.025);
            let gap = swing(&mut mj, goal, speed);
            let a = mj.helper_audit().expect("helper");
            let without = swing(&mut scene(false, 0.025), goal, speed);
            println!(
                "speed {speed} true gap {:.0} mm, {} yields; without giving way {:.0} mm",
                1e3 * gap,
                a.yields,
                1e3 * without
            );
            assert!(gap > SAFE_GAP_M, "arms came within {:.0} mm", 1e3 * gap);
            crashed += u32::from(without <= 0.0);
        }
    }
    assert!(
        crashed >= 6,
        "the test must be able to show a crash, got {crashed}"
    );
}

#[test]
fn the_working_arm_sees_the_helper_as_an_obstacle_and_not_as_an_object() {
    let mut mj = scene(true, 0.025);
    let mut kernel =
        ManipulationKernel::new(default_kernel_config(mj.spec().clone()).expect("cfg"), 7)
            .expect("kernel");
    // Reach toward the helper, short of making it leave.
    swing(&mut mj, &[0.60, 0.10, 0.0, -1.70, 0.0, 1.80, 0.785], 0.5);
    let mut cloud = PointCloudSoA::with_capacity(4096);
    mj.perceive_into_memory(&mut kernel.mem, &mut cloud);
    let high = (0..cloud.len())
        .filter(|&i| cloud.z[i] > 0.25 && cloud.y[i] > 0.36)
        .count();
    assert!(
        high > 50,
        "helper body missing from the obstacle points: {high}"
    );
    let ghosts = kernel
        .mem
        .clusters
        .iter()
        .filter(|c| c.centroid[2] > 0.12)
        .count();
    assert_eq!(ghosts, 0, "an arm was taken for an object");
}

const TALL: f64 = 0.05;

/// Hidden cells left in the open behind the block, as the front camera sees it, after two seconds.
/// Cells within two pixels of the block cannot be told from it and are not counted.
fn hidden_behind_the_block(mut mj: MujocoBackend) -> usize {
    const SPOT: [f32; 3] = [0.36, 0.0, 0.05];
    mj.use_cameras(&["front_cam"]);
    let mut kernel =
        ManipulationKernel::new(default_kernel_config(mj.spec().clone()).expect("cfg"), 7)
            .expect("kernel");
    kernel.mem.hand_goal = Some(SPOT);
    let mut cloud = PointCloudSoA::with_capacity(4096);
    for k in 0..2000 {
        if k % 40 == 0 {
            mj.perceive_into_memory(&mut kernel.mem, &mut cloud);
        }
        let (_, _, _, bias) = mj.live_kin_and_dyn();
        mj.step_torque(bias.as_slice(), 0.0);
    }
    let seen = kernel.mem.visibility.expect("shadow map");
    let f = seen.frontier();
    (0..f.len())
        .filter(|&i| f.x[i] < 0.40 && f.y[i].abs() < 0.05)
        .count()
}

#[test]
fn the_helper_shows_the_place_the_front_camera_cannot_see() {
    let one = MujocoBackend::new(&[block(TALL)], 0.001);
    let mut one = one.expect("one arm");
    one.set_perception_mode(PerceptionMode::DepthRaycast);
    let (alone, helped) = (
        hidden_behind_the_block(one),
        hidden_behind_the_block(scene(true, TALL)),
    );
    println!("hidden cells near the goal: {alone} alone, {helped} with the helper");
    assert!(alone > 20, "nothing was hidden to begin with: {alone}");
    assert!(helped * 4 < alone, "still hidden: {helped} of {alone}");
}

/// How often the helper changes its view in 15 seconds when the memory holds the cube, which is there,
/// and `lost`, which is not.
fn moves_in_15_seconds(lost: Option<[f32; 3]>) -> u32 {
    let mut mj = scene(true, 0.025);
    mj.use_cameras(&["front_cam"]);
    let mut kernel =
        ManipulationKernel::new(default_kernel_config(mj.spec().clone()).expect("cfg"), 7)
            .expect("kernel");
    let known = [Some(("cube", [0.45, 0.0, 0.025])), lost.map(|p| ("can", p))];
    for (name, at) in known.into_iter().flatten() {
        let (turn, half, kind) = (
            [1.0, 0.0, 0.0, 0.0],
            [0.025; 3],
            MaterialClass::RigidPlastic,
        );
        let objects = &mut kernel.mem.objects;
        objects
            .upsert_object(name, 1, at, turn, half, kind, 0.0, 0.5, false, 0)
            .expect("slot");
    }
    let mut cloud = PointCloudSoA::with_capacity(4096);
    for k in 0..15_000 {
        if k % 40 == 0 {
            mj.perceive_into_memory(&mut kernel.mem, &mut cloud);
        }
        let (_, _, _, bias) = mj.live_kin_and_dyn();
        mj.step_torque(bias.as_slice(), 0.0);
    }
    mj.helper_audit().expect("helper").moves
}

#[test]
fn the_helper_searches_for_a_lost_object_and_otherwise_stays() {
    assert_eq!(moves_in_15_seconds(None), 0, "the cube is in plain view");
    let moves = moves_in_15_seconds(Some([0.65, -0.30, 0.025]));
    assert!(
        moves >= 2,
        "nothing lies there, yet {moves} views were tried"
    );
}
