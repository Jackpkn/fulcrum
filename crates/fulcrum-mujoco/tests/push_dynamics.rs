//! Pushing objects whose weight is hidden off-center (half-full crate, loaded tray, hammer).
//!
//! The camera sees only the outline, so the center of mass has to be inferred from how the object
//! answers a push. Panda + depth perception; the score uses simulator ground truth.
//! Run with `--nocapture` for the table.

mod common;

use fulcrum_control::ManipulationKernel;
use fulcrum_mujoco::{
    MujocoBackend, PerceptionMode, RobotPreset, SceneExtras, SceneObjectSpec, default_kernel_config,
};
use fulcrum_types::{CommandOp, CommandPacket};

const POS_TOL_M: f64 = 0.03;
const YAW_TOL_RAD: f64 = 0.26;
/// Ratchet for the fixed 20-case table: raise it when pushing improves, never lower it.
const MIN_AT_GOAL: usize = 16;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    half: [f64; 3],
    /// Fraction of the half-extent by which the weight sits off-center.
    load: [f64; 2],
    yaw_deg: f64,
    start: [f64; 2],
    goal: [f64; 2],
}

struct Row {
    case: Case,
    ok: bool,
    err_m: f64,
    yaw_rad: f64,
    sim_s: f64,
    fault: String,
}

fn yaw_of(q: [f32; 4]) -> f64 {
    let [w, x, y, z] = q.map(f64::from);
    (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z))
}

fn body(mj: &MujocoBackend) -> ([f32; 3], [f32; 4]) {
    let b = mj.inspect_scene_bodies();
    let b = b
        .iter()
        .find(|b| b.name_str() == "obj_load")
        .expect("obj_load");
    (b.center, b.quat)
}

fn run(case: Case) -> Row {
    let spec = SceneObjectSpec {
        name: "load".into(),
        pos: [case.start[0], case.start[1], case.half[2]],
        half_extents: case.half,
        mass_kg: 0.38,
        rgba: [0.55, 0.36, 0.85, 1.0],
        com_offset: [
            case.load[0] * case.half[0],
            case.load[1] * case.half[1],
            0.0,
        ],
        ..Default::default()
    };
    let mut mj = MujocoBackend::new_benchmark(
        RobotPreset::FrankaPanda,
        &[spec],
        &[case.yaw_deg.to_radians()],
        &SceneExtras::default(),
        0.001,
    )
    .expect("backend");
    mj.set_perception_mode(PerceptionMode::DepthRaycast);
    let cfg = default_kernel_config(fulcrum_control::RobotBackend::spec(&mj).clone()).expect("cfg");
    let mut kernel = ManipulationKernel::new(cfg, 7).expect("kernel");
    let key = common::tag_nearest(&mut kernel, &mut mj, "load", case.start);
    let yaw0 = yaw_of(body(&mj).1);
    if let Ok(path) = std::env::var("PUSH_RECORD") {
        mj.record_to(path.as_ref()).expect("recording");
    }
    let rec = kernel.execute_command(
        &mut mj,
        CommandPacket {
            cmd_id: 2,
            op: CommandOp::Push as u32,
            primary: key,
            target_pos: [
                case.goal[0] as f32,
                case.goal[1] as f32,
                case.half[2] as f32,
            ],
            ..Default::default()
        },
        None,
    );
    let (c, q) = body(&mj);
    let dyaw = yaw_of(q) - yaw0;
    Row {
        case,
        ok: rec.ok == 1,
        err_m: (c[0] as f64 - case.goal[0]).hypot(c[1] as f64 - case.goal[1]),
        yaw_rad: dyaw.sin().atan2(dyaw.cos()),
        sim_s: kernel.last_trace.sim_time_ms as f64 / 1e3,
        fault: if rec.ok == 1 {
            String::new()
        } else {
            rec.fault.to_string()
        },
    }
}

fn cases() -> Vec<Case> {
    let crate_ = ("crate", [0.068, 0.058, 0.028]);
    let bar = ("bar", [0.085, 0.030, 0.028]);
    let mut out = Vec::new();
    for (name, half) in [crate_, bar] {
        for load in [[0.0, 0.0], [0.6, 0.0], [-0.6, 0.0], [0.0, 0.6], [0.5, -0.5]] {
            for (yaw_deg, start, goal) in [
                (0.0, [0.46, -0.10], [0.42, 0.14]),
                (20.0, [0.42, 0.12], [0.48, -0.10]),
            ] {
                out.push(Case {
                    name,
                    half,
                    load,
                    yaw_deg,
                    start,
                    goal,
                });
            }
        }
    }
    out
}

/// Random boxes, loads, headings and goals for held-out checks (`PUSH_SEED=<n>`).
fn random_cases(seed: u64, n: usize) -> Vec<Case> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut u = move |lo: f64, hi: f64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        lo + (hi - lo) * ((s >> 11) as f64 / (1u64 << 53) as f64)
    };
    (0..n)
        .map(|i| {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            Case {
                name: "random",
                half: [u(0.05, 0.09), u(0.028, 0.05), u(0.024, 0.032)],
                load: [u(-0.65, 0.65), u(-0.65, 0.65)],
                yaw_deg: u(-40.0, 40.0),
                start: [u(0.40, 0.48), -side * u(0.09, 0.13)],
                goal: [u(0.40, 0.48), side * u(0.08, 0.14)],
            }
        })
        .collect()
}

#[test]
fn hidden_load_push_table() {
    let mut cases = match std::env::var("PUSH_SEED") {
        Ok(seed) => random_cases(seed.parse().expect("seed"), 16),
        Err(_) => cases(),
    };
    if let Ok(i) = std::env::var("PUSH_CASE") {
        cases = vec![cases[i.parse::<usize>().expect("case index")]];
    }
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get() / 2)
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut rows: Vec<(usize, Row)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&c) = cases.get(i) else { break out };
                        out.push((i, run(c)));
                    }
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("worker"))
            .collect()
    });
    rows.sort_by_key(|r| r.0);
    println!(
        "\n{:<6} {:>5} {:>5} {:>5}  {:>6} {:>7} {:>6}  result",
        "object", "loadx", "loady", "yaw0", "err_mm", "turn_dg", "sim_s"
    );
    let (mut pos, mut pose, mut silent) = (0, 0, 0);
    for (_, r) in &rows {
        let at_goal = r.err_m <= POS_TOL_M;
        let upright = r.yaw_rad.abs() <= YAW_TOL_RAD;
        pos += usize::from(at_goal);
        pose += usize::from(at_goal && upright);
        silent += usize::from(r.ok && r.err_m > 0.05);
        println!(
            "{:<6} {:>5.1} {:>5.1} {:>5.0}  {:>6.1} {:>7.1} {:>6.1}  {} {}",
            r.case.name,
            r.case.load[0],
            r.case.load[1],
            r.case.yaw_deg,
            r.err_m * 1e3,
            r.yaw_rad.to_degrees(),
            r.sim_s,
            if r.ok { "ok" } else { "fault" },
            r.fault
        );
    }
    println!(
        "PUSH SCORE position={pos}/{n} position+heading={pose}/{n}",
        n = rows.len()
    );
    assert_eq!(silent, 0, "push reported success away from the goal");
    if rows.len() == 20 {
        assert!(
            pos >= MIN_AT_GOAL,
            "push score regressed: {pos} < {MIN_AT_GOAL}"
        );
    }
}
