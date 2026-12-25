//! What a touch zone allows and what it still forbids.

use fulcrum_control::{ObstacleScope, ObstacleSet, RobotBackend, SweptVerifier, TouchZone};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{HOME_Q, MujocoBackend, default_kernel_config};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{MaterialClass, VisibilityState};

/// In the hand's own frame (m): x along the pads, y the way the jaws open, z out of the hand.
const BESIDE_A_FINGER: [f64; 3] = [0.0, 0.062, 0.0];
const IN_A_FINGER: [f64; 3] = [0.0, 0.045, 0.0];
const ON_THE_HOUSING: [f64; 3] = [0.0, 0.0, -0.036];
const UNDER_THE_HOUSING: [f64; 3] = [0.0, 0.0, -0.028];
const BESIDE_THE_WRIST: [f64; 3] = [0.050, 0.0, -0.150];

/// Whether the hand may be where it is with something at this place of its frame.
fn allowed(at: [f64; 3], fragility: f32, touch: Option<f32>) -> bool {
    allowed_moving(at, fragility, touch, (0.0, false))
}

fn allowed_moving(
    at: [f64; 3],
    fragility: f32,
    touch: Option<f32>,
    (speed, held): (f32, bool),
) -> bool {
    let backend = MujocoBackend::new(&[], 0.001).unwrap();
    let cfg = default_kernel_config(backend.spec().clone()).unwrap();
    let mut mem = WorldMemory::new(cfg.spatial);
    let fk = backend.forward_kinematics(&HOME_Q);
    let p = fk.ee_pos + fk.ee_rot * nalgebra::Vector3::from(at);
    let p = [p.x as f32, p.y as f32, p.z as f32];
    let label = mem.objects.upsert_object(
        "neighbour",
        1,
        p,
        [1.0, 0.0, 0.0, 0.0],
        [0.004; 3],
        MaterialClass::RigidPlastic,
        0.2,
        0.3,
        false,
        0,
    );
    let slot = mem.objects.get_mut(label.unwrap()).unwrap();
    slot.fragility = fragility;
    slot.vel_world = [speed, 0.0, 0.0];
    if held {
        slot.visibility = VisibilityState::HeldByGripper as u8;
    }
    let mut cloud = PointCloudSoA::with_capacity(1);
    cloud.push(p);
    mem.esdf
        .update_from_cloud(&cloud, mem.objects.active_slots(), 0);
    let scope = ObstacleScope {
        touch: touch.map(|away| TouchZone {
            at: [fk.ee_pos.x as f32 + away, fk.ee_pos.y as f32],
            reach_m: 0.16,
            room_m: 0.0,
        }),
        ..Default::default()
    };
    let obs = ObstacleSet::from_memory(&mem, scope, None);
    let mut verifier = SweptVerifier::new();
    let found = verifier.check_config(&backend, &HOME_Q, &obs, None, &cfg.spatial);
    found.is_ok()
}

#[test]
fn a_finger_may_brush_what_stands_beside_it_only_in_the_zone() {
    assert!(!allowed(BESIDE_A_FINGER, 0.0, None));
    assert!(allowed(BESIDE_A_FINGER, 0.0, Some(0.0)));
    assert!(!allowed(BESIDE_A_FINGER, 0.0, Some(0.5)));
}

#[test]
fn nothing_may_be_inside_a_finger() {
    assert!(!allowed(IN_A_FINGER, 0.0, Some(0.0)));
}

#[test]
fn the_housing_may_come_close_but_not_touch() {
    assert!(!allowed(UNDER_THE_HOUSING, 0.0, None));
    assert!(allowed(UNDER_THE_HOUSING, 0.0, Some(0.0)));
    assert!(!allowed(ON_THE_HOUSING, 0.0, Some(0.0)));
}

#[test]
fn the_wrist_keeps_its_distance() {
    assert!(!allowed(BESIDE_THE_WRIST, 0.0, Some(0.0)));
}

#[test]
fn delicate_things_are_never_brushed() {
    assert!(!allowed(BESIDE_A_FINGER, 0.8, Some(0.0)));
}

/// Whether the hand may be where it is with this place of its frame in a shadow of the cameras.
fn allowed_unseen(at: [f64; 3]) -> bool {
    let backend = MujocoBackend::new(&[], 0.001).unwrap();
    let cfg = default_kernel_config(backend.spec().clone()).unwrap();
    let fk = backend.forward_kinematics(&HOME_Q);
    let p = fk.ee_pos + fk.ee_rot * nalgebra::Vector3::from(at);
    let mut obs = ObstacleSet::with_capacity(1);
    obs.quantization_m = 0.007;
    obs.unseen.push([p.x as f32, p.y as f32, p.z as f32]);
    let mut verifier = SweptVerifier::new();
    let found = verifier.check_config(&backend, &HOME_Q, &obs, None, &cfg.spatial);
    found.is_ok()
}

/// The hand hides the inside of the box it goes into. A can was not set down there four times in a row, because the
/// shadow counted as solid.
#[test]
fn a_finger_may_feel_where_nothing_is_seen_but_the_rest_stays_out() {
    assert!(allowed_unseen(IN_A_FINGER));
    assert!(!allowed_unseen(ON_THE_HOUSING));
    assert!(!allowed_unseen(BESIDE_THE_WRIST));
}

#[test]
fn what_moves_is_never_brushed_unless_it_is_in_the_hand() {
    assert!(allowed_moving(
        BESIDE_A_FINGER,
        0.0,
        Some(0.0),
        (0.0, false)
    ));
    assert!(!allowed_moving(
        BESIDE_A_FINGER,
        0.0,
        Some(0.0),
        (0.03, false)
    ));
    assert!(allowed_moving(
        BESIDE_A_FINGER,
        0.0,
        Some(0.0),
        (0.03, true)
    ));
}
