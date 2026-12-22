//! Object zoo: how far the harness generalizes beyond boxes. Everyday objects are approximated by
//! physics primitives (orange/lime = sphere, banana = lying capsule, can = cylinder, dinner plate
//! and saucer = flat cylinders), perceived with depth only, and driven through pick / carry / push
//! / stack exactly as a VLM would. Ground truth comes from the simulator.
//!
//! Same contract as the disturbance matrix: zero silent failures, and a success-count ratchet.
//! Run with `--nocapture` for the capability table.

mod common;

use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    MujocoBackend, ObjectShape, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec,
    default_kernel_config,
};
use fulcrum_types::{CommandOp, CommandPacket, FaultKind, ObjectKey};

/// Ratchet: raise when the harness handles more of the zoo; never lower.
const MIN_SUCCEEDED: usize = 12;
const GOAL_TOL_M: f32 = 0.04;
const START: [f64; 2] = [0.46, -0.10];
const GOAL: [f32; 2] = [0.40, 0.18];

#[derive(Clone, Copy)]
struct Item {
    name: &'static str,
    shape: ObjectShape,
    half_extents: [f64; 3],
    mass_kg: f64,
    yaw_deg: f64,
}

const ORANGE: Item = Item {
    name: "orange",
    shape: ObjectShape::Sphere,
    half_extents: [0.037; 3],
    mass_kg: 0.15,
    yaw_deg: 0.0,
};
const LIME: Item = Item {
    name: "lime",
    shape: ObjectShape::Sphere,
    half_extents: [0.024; 3],
    mass_kg: 0.06,
    yaw_deg: 0.0,
};
const BANANA: Item = Item {
    name: "banana",
    shape: ObjectShape::Capsule,
    half_extents: [0.09, 0.019, 0.019],
    mass_kg: 0.12,
    yaw_deg: 30.0,
};
const CAN: Item = Item {
    name: "can",
    shape: ObjectShape::Cylinder,
    half_extents: [0.033, 0.033, 0.06],
    mass_kg: 0.2,
    yaw_deg: 0.0,
};
const PLATE: Item = Item {
    name: "plate",
    shape: ObjectShape::Cylinder,
    half_extents: [0.11, 0.11, 0.01],
    mass_kg: 0.35,
    yaw_deg: 0.0,
};
const SAUCER: Item = Item {
    name: "saucer",
    shape: ObjectShape::Cylinder,
    half_extents: [0.035, 0.035, 0.006],
    mass_kg: 0.08,
    yaw_deg: 0.0,
};
const CUBE: Item = Item {
    name: "cube",
    shape: ObjectShape::Box,
    half_extents: [0.024; 3],
    mass_kg: 0.12,
    yaw_deg: 0.0,
};

#[derive(Clone, Copy, Debug)]
enum Task {
    Pick,
    Carry,
    Push,
    /// Put the item on a second instance of the same kind (plate on plate) at `GOAL`.
    StackOnTwin,
}

#[derive(Debug)]
enum Outcome {
    Succeeded,
    #[allow(dead_code)]
    SafeFault(String),
    Silent(String),
}

struct Scene {
    backend: MujocoBackend,
    kernel: ManipulationKernel,
    key: ObjectKey,
    twin: Option<ObjectKey>,
}

fn spec(item: Item, name: String, xy: [f64; 2]) -> SceneObjectSpec {
    SceneObjectSpec {
        name,
        pos: [xy[0], xy[1], item.half_extents[2]],
        half_extents: item.half_extents,
        mass_kg: item.mass_kg,
        rgba: [0.9, 0.55, 0.1, 1.0],
        shape: item.shape,
        ..Default::default()
    }
}

fn twin_name(item: Item) -> String {
    format!("{}_base", item.name)
}

fn scene(item: Item, with_twin: bool) -> Scene {
    let mut objs = vec![spec(item, item.name.into(), START)];
    let mut yaws = vec![item.yaw_deg.to_radians()];
    if with_twin {
        objs.push(spec(
            item,
            twin_name(item),
            [GOAL[0] as f64, GOAL[1] as f64],
        ));
        yaws.push(0.0);
    }
    let mut backend = MujocoBackend::new_benchmark(
        RobotPreset::FrankaPanda,
        &objs,
        &yaws,
        &SceneExtras::default(),
        0.001,
    )
    .expect("mujoco backend");
    backend.set_perception_mode(PerceptionMode::DepthRaycast);
    let cfg = default_kernel_config(backend.spec().clone()).expect("kernel config");
    let mut kernel = ManipulationKernel::new(cfg, 7).expect("kernel");
    let key = common::tag_nearest(&mut kernel, &mut backend, item.name, START);
    let twin = with_twin.then(|| {
        common::tag_nearest(
            &mut kernel,
            &mut backend,
            &twin_name(item),
            [GOAL[0] as f64, GOAL[1] as f64],
        )
    });
    Scene {
        backend,
        kernel,
        key,
        twin,
    }
}

fn command(task: Task, s: &Scene, item: Item) -> CommandPacket {
    let rest_z = item.half_extents[2] as f32;
    let goal = [GOAL[0], GOAL[1], rest_z];
    let base = CommandPacket {
        cmd_id: 2,
        primary: s.key,
        allow_auto_clear_blocker: 1,
        ..Default::default()
    };
    match task {
        Task::Pick => CommandPacket {
            op: CommandOp::Pick as u32,
            ..base
        },
        Task::Carry => CommandPacket {
            op: CommandOp::Carry as u32,
            target_pos: goal,
            ..base
        },
        Task::Push => CommandPacket {
            op: CommandOp::Push as u32,
            target_pos: goal,
            ..base
        },
        Task::StackOnTwin => CommandPacket {
            op: CommandOp::Stack as u32,
            secondary: s.twin.expect("twin"),
            ..base
        },
    }
}

fn ground_truth(task: Task, s: &Scene, item: Item) -> Result<(), String> {
    let c = common::body_center(&s.backend, item.name);
    let rest_z = item.half_extents[2] as f32;
    let off_goal = (c[0] - GOAL[0]).hypot(c[1] - GOAL[1]);
    let at = || format!("at ({:.3},{:.3},{:.3})", c[0], c[1], c[2]);
    match task {
        Task::Pick if c[2] > rest_z + 0.03 => Ok(()),
        Task::Carry | Task::Push if off_goal < GOAL_TOL_M && c[2] < rest_z + 0.02 => Ok(()),
        Task::StackOnTwin => {
            let base = common::body_center(&s.backend, &twin_name(item));
            let on_top = c[2] > base[2] + rest_z
                && (c[0] - base[0]).hypot(c[1] - base[1]) < item.half_extents[0] as f32;
            if on_top {
                Ok(())
            } else {
                Err(format!("not on its twin, {}", at()))
            }
        }
        Task::Pick => Err(format!("not lifted, {}", at())),
        Task::Carry | Task::Push => Err(format!("{:.0}mm from goal, {}", off_goal * 1e3, at())),
    }
}

fn run(item: Item, task: Task) -> Outcome {
    let mut s = scene(item, matches!(task, Task::StackOnTwin));
    let cmd = command(task, &s, item);
    let rec = s.kernel.execute_command(&mut s.backend, cmd, None);
    match (rec.ok == 1, ground_truth(task, &s, item)) {
        (true, Ok(())) => Outcome::Succeeded,
        (true, Err(why)) => Outcome::Silent(why),
        (false, _) if rec.fault.kind != FaultKind::None => {
            Outcome::SafeFault(rec.fault.to_string())
        }
        (false, _) => Outcome::Silent("failed without a typed fault".into()),
    }
}

#[test]
fn everyday_objects_capability_table() {
    let cases: Vec<(Item, Task)> = vec![
        (CUBE, Task::Pick),
        (CUBE, Task::Carry),
        (CUBE, Task::Push),
        (ORANGE, Task::Pick),
        (ORANGE, Task::Carry),
        (ORANGE, Task::Push),
        (LIME, Task::Pick),
        (LIME, Task::Carry),
        (BANANA, Task::Pick),
        (BANANA, Task::Carry),
        (BANANA, Task::Push),
        (CAN, Task::Pick),
        (CAN, Task::Carry),
        (PLATE, Task::Pick),
        (PLATE, Task::Push),
        (PLATE, Task::StackOnTwin),
        (SAUCER, Task::Pick),
        (SAUCER, Task::StackOnTwin),
    ];
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(cases.len());
    let results: Vec<((Item, Task), Outcome)> = std::thread::scope(|s| {
        let hs: Vec<_> = cases
            .chunks(cases.len().div_ceil(workers))
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(i, t)| ((i, t), run(i, t)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("zoo thread"))
            .collect()
    });

    println!("\n{:<8} {:<12} outcome", "object", "task");
    for ((item, task), outcome) in &results {
        println!("{:<8} {:<12} {:?}", item.name, format!("{task:?}"), outcome);
    }
    let succeeded = results
        .iter()
        .filter(|(_, o)| matches!(o, Outcome::Succeeded))
        .count();
    println!(
        "ZOO SCORE succeeded={succeeded}/{} (ratchet floor {MIN_SUCCEEDED})",
        results.len()
    );

    let silent: Vec<String> = results
        .iter()
        .filter_map(|((i, t), o)| match o {
            Outcome::Silent(why) => Some(format!("{}/{t:?}: {why}", i.name)),
            _ => None,
        })
        .collect();
    assert!(silent.is_empty(), "silent failures:\n{}", silent.join("\n"));
    assert!(
        succeeded >= MIN_SUCCEEDED,
        "zoo score regressed: {succeeded} < {MIN_SUCCEEDED}"
    );
}
