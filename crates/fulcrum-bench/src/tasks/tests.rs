//! Every task must load, start unsolved, and be judged solved once the right thing is physically done.

use super::all;
use crate::events::{Event, When};
use crate::fixtures::{CABLE_R, SOCKET_H, THREAD_TURNS, TOWEL_GRID};
use crate::goal::Goal;
use crate::realism::Realism;
use crate::task::{Episode, Task};
use crate::world::{Workcell, World};
use fulcrum_control::RobotBackend;

fn task(name: &str) -> Box<dyn Task> {
    all().into_iter().find(|t| t.name() == name).expect(name)
}

fn start(name: &str, seed: u64) -> (Episode, World) {
    let ep = task(name).build(seed, false);
    let world = World::new(&ep, &Realism::default(), seed).expect(name);
    (ep, world)
}

/// Move a thing down as a firm hand would, then let go and see what the judge says.
fn press_down(world: &mut World, thing: &str, xy: [f64; 2], from: f64, to: f64) {
    for k in 0..=200 {
        let z = from + (to - from) * f64::from(k) / 200.0;
        let mj = world.truth();
        mj.simulate_human_nudge_pose(thing, [xy[0], xy[1], z], 0.0)
            .expect(thing);
        world.rest(0.002);
    }
}

#[test]
fn every_task_starts_unsolved_in_every_condition() {
    for t in all() {
        for (disturbed, messy) in [(false, false), (true, true)] {
            for seed in 1..=3 {
                let ep = t.build(seed, disturbed);
                let realism = if messy {
                    Realism::messy(seed)
                } else {
                    Realism::default()
                };
                let world =
                    World::new(&ep, &realism, seed).unwrap_or_else(|e| panic!("{}: {e}", t.name()));
                let v = world.finish();
                assert!(!v.done, "{} is solved by doing nothing", t.name());
                assert!(
                    v.progress < 0.01,
                    "{} {seed} gives {} for nothing: {:?}",
                    t.name(),
                    v.progress,
                    v.goals
                );
            }
        }
    }
}

#[test]
fn a_surprise_does_not_change_the_layout() {
    for t in all().iter().filter(|t| t.name() != "towel") {
        let (a, b) = (t.build(5, false), t.build(5, true));
        for o in &a.scene.objects {
            let same = b
                .scene
                .objects
                .iter()
                .find(|p| p.name == o.name)
                .expect("same things");
            assert_eq!(format!("{o:?}"), format!("{same:?}"), "{}", t.name());
        }
        // The clutter and every error around the task stay the same too.
        let (mut a, mut b) = (a, b);
        let messy = Realism::messy(5);
        messy.dress(&mut a.scene, 5);
        messy.dress(&mut b.scene, 5);
        let mu = messy.frictions(&b.scene, 5);
        assert!(messy.frictions(&a.scene, 5).iter().all(|f| mu.contains(f)));
        for o in &a.scene.objects {
            let same = b.scene.objects.iter().find(|p| p.name == o.name);
            assert_eq!(
                format!("{:?}", Some(o)),
                format!("{same:?}"),
                "{}",
                t.name()
            );
        }
        assert!(a.events.is_empty() && !b.events.is_empty(), "{}", t.name());
    }
}

/// Tasks whose goals are places for loose things: put each there and let it rest.
#[test]
fn putting_things_where_they_belong_is_judged_done() {
    for name in [
        "single_control",
        "conveyor",
        "bin",
        "handoff",
        "kitting_20_steps",
        "unpack_unknown",
    ] {
        let (ep, mut world) = start(name, 2);
        let mut slots = std::collections::HashMap::new();
        for pass in [true, false] {
            for g in ep.goals.iter().filter(|g| g.ever == pass) {
                let Goal::Within { things, area, .. } = &g.goal else {
                    unreachable!()
                };
                let thing = things[0].trim_start_matches("obj_");
                let o = ep
                    .scene
                    .objects
                    .iter()
                    .find(|o| o.name == thing)
                    .expect(thing);
                let base = area
                    .frame
                    .as_ref()
                    .map_or([0.0; 3], |f| world.truth().body_pose(f).expect(f).0);
                let size = [area.hi[0] - area.lo[0], area.hi[1] - area.lo[1]];
                let n = slots.entry(format!("{area:?}")).or_insert(0usize);
                let cols = if size[0] > 0.15 {
                    3
                } else {
                    1 + usize::from(size[0] > 0.10)
                };
                let rows = 1 + (size[1] / 0.055) as usize;
                let at = |i: usize, k: usize, n: usize| {
                    base[i] + area.lo[i] + size[i] * (k as f64 + 0.5) / n as f64
                };
                let to = [
                    at(0, *n % cols, cols),
                    at(1, (*n / cols) % rows, rows),
                    o.half_extents[2] + 0.006,
                ];
                *n += 1;
                world
                    .truth()
                    .simulate_human_nudge_pose(thing, to, 0.0)
                    .expect(thing);
                world.rest(0.12);
            }
        }
        let v = world.finish();
        assert!(v.done, "{name}: {:?}", v.goals);
    }
}

#[test]
fn a_plug_pushed_in_stays_in_and_a_loose_one_does_not_count() {
    let (_, mut world) = start("plug", 3);
    let at = world.truth().body_pose("obj_socket").expect("socket").0;
    let xy = [at[0], at[1]];
    press_down(&mut world, "plug", xy, SOCKET_H + 0.03, SOCKET_H + 0.012);
    world.rest(0.3);
    assert!(
        !world.judge().done,
        "a plug resting on the springs is not fully in"
    );
    press_down(&mut world, "plug", xy, SOCKET_H + 0.012, SOCKET_H + 0.0005);
    let v = world.finish();
    assert!(v.done, "{:?}", v.goals);
}

#[test]
fn a_cap_turned_down_its_thread_is_tight() {
    let (_, mut world) = start("screw", 1);
    let full = THREAD_TURNS * std::f64::consts::TAU;
    let start_z = world.truth().body_pose("bottle_cap").expect("cap").0[2];
    world
        .truth()
        .set_joint("bottle_drop", THREAD_TURNS * 0.004)
        .expect("thread");
    world
        .truth()
        .set_joint("bottle_spin", full * 0.6)
        .expect("cap");
    world
        .truth()
        .set_joint("bottle_drop", 0.6 * THREAD_TURNS * 0.004)
        .expect("thread");
    world.rest(0.3);
    let half = world.judge();
    assert!(!half.done && half.progress > 0.4, "{half:?}");
    world.truth().set_joint("bottle_spin", full).expect("cap");
    world
        .truth()
        .set_joint("bottle_drop", THREAD_TURNS * 0.004)
        .expect("thread");
    world.rest(0.3);
    let z = world.truth().body_pose("bottle_cap").expect("cap").0[2];
    assert!(
        (start_z - z - 0.006).abs() < 0.001,
        "the thread pulls the cap down: {}",
        start_z - z
    );
    let v = world.finish();
    assert!(v.done, "{:?}", v.goals);
}

/// Lay the whole cable straight with its first link at `at`.
fn lay_cable(world: &mut World, straight: &[f64], at: [f64; 3]) {
    let first = world.truth().body_pose("obj_cable").expect("cable").0;
    let now = world.truth().qpos();
    let near = |w: &[f64]| (0..3).all(|i| (w[i] - first[i]).abs() < 1e-4);
    let k = now.windows(3).position(near).expect("free joint");
    let mut q = straight.to_vec();
    q[k..k + 3].copy_from_slice(&at);
    world.truth().set_qpos(&q).expect("same scene");
}

#[test]
fn a_cable_in_all_clips_stays_there_and_one_lying_on_them_does_not_count() {
    let (_, mut world) = start("cable", 1);
    let straight = world.truth().qpos();
    let clip = world.truth().body_pose("obj_clip_2").expect("clip").0;
    let first = clip[1] - 0.024 * 6.5;
    lay_cable(&mut world, &straight, [clip[0], first, 0.024]);
    world.rest(1.0);
    let v = world.judge();
    assert!(
        v.progress < 0.01,
        "the springs hold a loose cable up: {:?}",
        v.goals
    );
    lay_cable(&mut world, &straight, [clip[0], first, CABLE_R + 0.0005]);
    world.rest(1.0);
    let v = world.finish();
    assert!(v.done, "{:?}", v.goals);
}

/// The grid's points move freely, so a fold is the mirror image of one half, a little higher.
#[test]
fn a_mirrored_towel_is_folded() {
    let (_, mut world) = start("towel", 1);
    let [nx, ny] = TOWEL_GRID;
    let mut q = world.truth().qpos();
    let first = q.len() - 3 * nx * ny;
    // Free objects come first; the towel's joints are the last ones in the scene.
    for ix in 0..nx {
        for iy in 0..ny / 2 {
            let (a, b) = (
                first + 3 * (ix * ny + iy),
                first + 3 * (ix * ny + ny - 1 - iy),
            );
            let step = (ny - 1 - 2 * iy) as f64 * 0.026;
            q[a + 1] = q[b + 1] + step;
            q[a + 2] = q[b + 2] + 0.008;
            q[a] = q[b];
        }
    }
    world.truth().set_qpos(&q).expect("same scene");
    let v = world.finish();
    assert!(v.done, "{:?}", v.goals);
}

#[test]
fn a_person_moves_a_thing_and_waits_while_the_hand_is_near() {
    let mut ep = task("bin").build(1, false);
    let world = World::new(&ep, &Realism::default(), 1).expect("world");
    let hand = world.forward_kinematics(&world.state().q).ee_pos;
    let far = [0.6, -0.3, 0.05];
    ep.events = vec![
        Event::moves(When::After(0.5), "wanted", far, 0.0),
        Event::moves(
            When::After(0.5),
            "thing_1",
            [hand.x, hand.y, hand.z - 0.05],
            0.0,
        ),
    ];
    let mut world = World::new(&ep, &Realism::default(), 1).expect("world");
    world.rest(2.0);
    let v = world.judge();
    assert_eq!((v.happened.len(), v.missed.len()), (1, 1), "{v:?}");
    let at = world.truth().body_pose("obj_wanted").expect("body").0;
    assert!((at[0] - far[0]).hypot(at[1] - far[1]) < 0.03, "{at:?}");
}

#[test]
fn things_are_pointed_at_where_they_came_to_rest() {
    let t = task("bin");
    for seed in 1..=4 {
        let ep = t.build(seed, false);
        let mut world = World::new(&ep, &Realism::default(), seed).expect("world");
        let mut request = world.point(&ep.request);
        let at = world.truth().body_pose("obj_wanted").expect("body").0;
        let p = request.pointed_mut()[0].at;
        assert!((p[0] - at[0]).hypot(p[1] - at[1]) < 0.001, "{p:?} {at:?}");
    }
}

#[test]
fn nobody_undoes_work_after_the_solver_stopped() {
    let mut ep = task("single_control").build(1, false);
    ep.events = vec![Event::moves(
        When::After(0.05),
        "cube",
        [0.6, 0.3, 0.05],
        0.0,
    )];
    let v = World::new(&ep, &Realism::default(), 1)
        .expect("world")
        .finish();
    assert!(v.happened.is_empty() && v.missed.len() == 1, "{v:?}");
}

#[test]
fn cameras_see_the_towel() {
    let (_, mut world) = start("towel", 1);
    let (depth, cam) = world
        .truth()
        .render_depth_raycast("overhead_cam", 96, 72)
        .expect("camera");
    let above = |i: usize| {
        let (u, v) = ((i % 96) as f32, (i / 96) as f32);
        let d = depth[i];
        let ray = [(u - cam.cx) / cam.fx * d, -(v - cam.cy) / cam.fy * d, -d];
        cam.cam_pos[2] + (0..3).map(|k| cam.cam_rot[6 + k] * ray[k]).sum::<f32>()
    };
    let raised = (0..depth.len())
        .filter(|&i| (0.002..0.03).contains(&above(i)))
        .count();
    assert!(raised > 200, "only {raised} pixels lie on the towel");
}

#[test]
fn the_second_arm_follows_its_targets() {
    let (_, mut world) = start("handoff", 1);
    let mut q = world.second_arm_joints().expect("two arms");
    q[0] += 0.4;
    world.move_second_arm(q, 0.0).expect("two arms");
    world.rest(1.5);
    let now = world.second_arm_joints().expect("two arms");
    assert!((now[0] - q[0]).abs() < 0.03, "{now:?}");
    let (_, mut one) = start("single_control", 1);
    assert!(one.move_second_arm(q, 0.0).is_err());
}

/// With nothing left to do, today's system must be able to say so.
#[test]
fn an_empty_box_is_seen_as_empty() {
    use crate::baseline::{Baseline, Solver};
    let mut ep = task("unpack_unknown").build(1, false);
    ep.scene.objects.clear();
    ep.scene.yaws.clear();
    ep.goals.clear();
    let mut world = World::new(&ep, &Realism::default(), 1).expect("world");
    let request = world.point(&ep.request);
    let report = Baseline.solve(&mut world, &request).expect("runs");
    assert!(report.claimed && report.commands == 0, "{report:?}");
}
