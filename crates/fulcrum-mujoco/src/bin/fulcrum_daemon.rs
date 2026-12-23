//! Standalone real-time Fulcrum Kernel Daemon over zero-copy POSIX `mmap` shared memory.
//! Supports real Franka Emika Panda (7-DoF), 6-DoF industrial arm (`ur6`), or lightweight capsule arm,
//! and emits structured flight-recorder traces into SHM + optional JSONL file.

use clap::Parser;
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{
    DrawerSpec, MujocoBackend, PerceptionMode, PourSpec, RobotPreset, SceneExtras, SceneObjectSpec,
    default_kernel_config,
};
use fulcrum_shm::ShmBus;
use fulcrum_types::{EpisodeRecord, HarnessReport, MaterialClass, SkillEntry};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "fulcrum_daemon",
    about = "Fulcrum 1 kHz Robotics Kernel over Zero-Copy Shared Memory"
)]
struct Args {
    /// Path to POSIX memory-mapped Blackboard file.
    #[arg(long, default_value = "/tmp/fulcrum_bus.shm")]
    shm_path: PathBuf,
    /// Robot model preset: panda (real 7-DoF Franka Menagerie) | ur6 (6-DoF) | capsule (7-DoF)
    #[arg(long, default_value = "panda")]
    robot: String,
    /// Optional scene preset: benchmark | arena | stack | flip | blocker
    #[arg(long, default_value = "arena")]
    scene: String,
    /// Start with ZERO pre-registered labels in ObjectRegistry (pure open-world VLM cluster tagging!).
    #[arg(long, default_value_t = false)]
    start_untagged: bool,
    /// Randomize object XY positions and yaw orientations (0 = deterministic).
    #[arg(long, default_value_t = 0)]
    randomize_seed: u64,
    /// Perception pipeline: rgbd (real pinhole depth + NEON robot masking) | oracle (test surface sampling).
    #[arg(long, default_value = "rgbd")]
    perception: String,
    /// Path to export exact MJCF XML for live 3D viewer sync.
    #[arg(long, default_value = "/tmp/fulcrum_scene.xml")]
    export_xml: PathBuf,
    /// Optional JSONL flight-recorder trace log path.
    #[arg(long, default_value = "/tmp/fulcrum_trace.jsonl")]
    trace_log: PathBuf,
    /// Real-time pacing scale (0.0 = max speed, 1.0 = 1x real-time, 0.5 = 2x speed).
    #[arg(long, default_value_t = 0.0)]
    realtime_scale: f64,
    /// Maximum runtime seconds (0 = run until Ctrl-C).
    #[arg(long, default_value_t = 0)]
    max_seconds: u64,
    /// Learned per-object skill priors, loaded at start and saved after every command so grasp
    /// learning survives restarts. Empty string disables persistence.
    #[arg(long, default_value_t = default_skill_memory())]
    skill_memory: String,
    /// Print the harness failure report built from `--trace-log` and exit.
    #[arg(long, default_value_t = false)]
    report: bool,
}

fn default_skill_memory() -> String {
    std::env::var("HOME")
        .map(|h| format!("{h}/.fulcrum/skills.json"))
        .unwrap_or_default()
}

/// Missing file = fresh start. An unreadable file is moved aside to `*.bak` (never fatal, and
/// never silently overwritten by the next save).
fn load_skills(path: &Path) -> Vec<SkillEntry> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str(&text).unwrap_or_else(|e| {
        let backup = path.with_extension("json.bak");
        let moved = std::fs::rename(path, &backup);
        let _ = writeln!(
            std::io::stderr(),
            "unreadable skill memory {} ({e}); moved to {} ({moved:?}), starting fresh",
            path.display(),
            backup.display()
        );
        Vec::new()
    })
}

/// Atomic replace (write temp, rename) so a crash never leaves a half-written file.
fn save_skills(path: &Path, entries: &[SkillEntry]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(entries)?)?;
    std::fs::rename(tmp, path)
}

fn append_episode(path: &Path, rec: &EpisodeRecord) -> std::io::Result<()> {
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(rec)?)
}

fn parse_robot(name: &str) -> RobotPreset {
    match name.to_ascii_lowercase().as_str() {
        "ur6" | "6dof" => RobotPreset::Ur6Dof,
        "capsule" | "simple" => RobotPreset::Capsule7Dof,
        _ => RobotPreset::FrankaPanda,
    }
}

fn scene_objects(name: &str) -> Vec<SceneObjectSpec> {
    match name {
        "arena" => vec![
            SceneObjectSpec {
                name: "tall_blocker".into(),
                pos: [0.46, -0.236, 0.085],
                half_extents: [0.032, 0.032, 0.085],
                mass_kg: 0.16,
                rgba: [0.18, 0.48, 0.88, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "target_cube".into(),
                pos: [0.46, -0.165, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.95, 0.78, 0.15, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "brick_a".into(),
                pos: [0.46, 0.02, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.92, 0.45, 0.16, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "top_cube".into(),
                pos: [0.46, 0.14, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.24, 0.22, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "base_block".into(),
                pos: [0.46, 0.25, 0.025],
                half_extents: [0.042, 0.042, 0.025],
                mass_kg: 0.40,
                rgba: [0.20, 0.68, 0.42, 1.0],
                ..Default::default()
            },
        ],
        "flip" => vec![SceneObjectSpec {
            name: "brick_a".into(),
            pos: [0.46, 0.0, 0.024],
            half_extents: [0.024, 0.024, 0.024],
            mass_kg: 0.12,
            rgba: [0.92, 0.45, 0.16, 1.0],
            ..Default::default()
        }],
        "blocker" => vec![
            SceneObjectSpec {
                name: "tall_blocker".into(),
                pos: [0.46, -0.056, 0.085],
                half_extents: [0.032, 0.032, 0.085],
                mass_kg: 0.16,
                rgba: [0.18, 0.48, 0.88, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "target_cube".into(),
                pos: [0.46, 0.015, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.95, 0.78, 0.15, 1.0],
                ..Default::default()
            },
        ],
        _ => vec![
            SceneObjectSpec {
                name: "base_block".into(),
                pos: [0.48, 0.14, 0.025],
                half_extents: [0.045, 0.045, 0.025],
                mass_kg: 0.35,
                rgba: [0.20, 0.68, 0.42, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "top_cube".into(),
                pos: [0.46, -0.14, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.24, 0.22, 1.0],
                ..Default::default()
            },
        ],
    }
}

fn build_scene_setup(name: &str, seed: u64) -> (Vec<SceneObjectSpec>, Vec<f64>, SceneExtras) {
    let mut objs = match name {
        "benchmark" => vec![
            SceneObjectSpec {
                name: "rotated_bar".into(),
                pos: [0.46, -0.02, 0.024],
                half_extents: [0.052, 0.018, 0.024],
                mass_kg: 0.14,
                rgba: [0.90, 0.28, 0.22, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "wide_crate".into(),
                pos: [0.36, -0.18, 0.028],
                half_extents: [0.068, 0.058, 0.028],
                mass_kg: 0.38,
                rgba: [0.55, 0.36, 0.85, 1.0],
                ..Default::default()
            },
        ],
        _ => scene_objects(name),
    };
    let mut yaws = vec![0.0; objs.len()];
    if name == "benchmark" {
        yaws[0] = 34.0_f64.to_radians();
        yaws[1] = -15.0_f64.to_radians();
    }
    if seed != 0 {
        let mut s = seed;
        let mut next_f = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f64) / ((1u64 << 31) as f64) - 0.5
        };
        for i in 0..objs.len() {
            objs[i].pos[0] += next_f() * 0.05;
            objs[i].pos[1] += next_f() * 0.05;
            yaws[i] += next_f() * 1.1;
        }
    }
    let extras = if name == "benchmark" {
        SceneExtras {
            camera: None,
            drawer: Some(DrawerSpec {
                pos: [0.34, 0.28],
                yaw_deg: 18.0,
                rail_friction: 1.5,
                max_slide: 0.14,
            }),
            pour: Some(PourSpec {
                pitcher_pos: [0.52, -0.18],
                bowl_pos: [0.54, 0.16],
                n_beads: 8,
            }),
        }
    } else {
        SceneExtras::default()
    };
    (objs, yaws, extras)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.report {
        let log = std::fs::read_to_string(&args.trace_log)
            .map_err(|e| format!("cannot read trace log {}: {e}", args.trace_log.display()))?;
        print!("{}", HarnessReport::from_jsonl(&log).to_markdown());
        return Ok(());
    }
    let preset = parse_robot(&args.robot);
    let (objs, yaws, extras) = build_scene_setup(&args.scene, args.randomize_seed);
    let mut backend = MujocoBackend::new_benchmark(preset, &objs, &yaws, &extras, 0.001)?;
    match args.perception.to_ascii_lowercase().as_str() {
        "rgbd" | "depth" => backend.set_perception_mode(PerceptionMode::DepthRaycast),
        "oracle" => backend.set_perception_mode(PerceptionMode::SimOracle),
        other => {
            return Err(format!(
                "unknown --perception mode '{other}' (expected 'rgbd' or 'oracle')"
            )
            .into());
        }
    }
    backend.set_realtime_scale(args.realtime_scale);
    std::fs::write(&args.export_xml, backend.model_xml())?;
    let cfg = default_kernel_config(backend.spec().clone())?;
    let mut kernel = ManipulationKernel::new(cfg, 42)?;
    let skill_memory = (!args.skill_memory.is_empty()).then(|| PathBuf::from(&args.skill_memory));
    if let Some(path) = &skill_memory {
        kernel.mem.skills.restore(&load_skills(path));
    }

    let untagged = args.start_untagged || args.scene == "benchmark";
    if !untagged {
        let now_ns = backend.state().timestamp_ns;
        let mut per_class_count: std::collections::HashMap<u64, u32> =
            std::collections::HashMap::new();
        for (idx, o) in objs.iter().enumerate() {
            let ch = fulcrum_types::class_hash(&o.name);
            let inst = per_class_count.entry(ch).or_insert(0);
            *inst += 1;
            let yaw = yaws.get(idx).copied().unwrap_or(0.0) as f32;
            let _ = kernel.mem.objects.upsert_object(
                &o.name,
                *inst,
                [o.pos[0] as f32, o.pos[1] as f32, o.pos[2] as f32],
                [(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()],
                [
                    o.half_extents[0] as f32,
                    o.half_extents[1] as f32,
                    o.half_extents[2] as f32,
                ],
                MaterialClass::RigidPlastic,
                0.3,
                0.35,
                false,
                now_ns,
            );
        }
    }

    let bus = ShmBus::create(&args.shm_path, true)?;
    let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(4096);
    backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
    kernel.mem.publish_to_shm(&bus);
    let init_st = backend.state();
    let init_fk = backend.forward_kinematics(&init_st.q);
    let mut init_telem = fulcrum_types::RobotTelemetry {
        timestamp_ns: init_st.timestamp_ns,
        mode: fulcrum_types::ControllerMode::Idle as u32,
        dof: backend.spec().dof as u32,
        ee_pos: [
            init_fk.ee_pos.x as f32,
            init_fk.ee_pos.y as f32,
            init_fk.ee_pos.z as f32,
        ],
        jaw_width_m: init_st.jaw_width_m as f32,
        ..Default::default()
    };
    for (i, &qv) in init_st.q.iter().take(fulcrum_types::MAX_DOF).enumerate() {
        init_telem.q[i] = qv as f32;
    }
    bus.publish_telemetry(&init_telem);

    let spec = backend.spec();
    println!(
        "fulcrum-daemon ready | robot={} dof={} capsules={} wrist={:.3}m palm_hw={:.3}m finger_len={:.3}m overhang={:.3}m | scene={} | shm={} | xml={} | pace={:.2}x | neon={}",
        spec.name,
        spec.dof,
        spec.link_capsules.len(),
        spec.wrist_length_m,
        spec.palm_half_width_m,
        spec.gripper_finger_length_m,
        spec.gripper_tip_overhang_m,
        args.scene,
        args.shm_path.display(),
        args.export_xml.display(),
        args.realtime_scale,
        fulcrum_simd::has_neon_simd(),
    );

    let start = std::time::Instant::now();
    let mut idle_ticks: u32 = 0;
    loop {
        if let Some(cmd) = bus.pop_command() {
            idle_ticks = 0;
            let receipt = kernel.execute_command(&mut backend, cmd, Some(&bus));
            let tr = &kernel.last_trace;
            // Never panic on a closed/broken stdout: a log write must not kill the control loop.
            let _ = writeln!(
                std::io::stdout().lock(),
                "[TRACE] cmd={} op={} ok={} dof={} wall={}ms sim={}ms plan={}us blk={}us tick(avg/p99/max)={}/{}/{}us ccd={} force={:.1}N fault={} link={}",
                receipt.cmd_id,
                cmd.op,
                receipt.ok,
                tr.dof,
                tr.total_wall_us / 1000,
                tr.sim_time_ms,
                tr.plan_us,
                tr.blocker_diag_us,
                tr.tick_avg_us,
                tr.tick_p99_us,
                tr.tick_max_us,
                tr.ccd_checks,
                receipt.peak_force_n,
                receipt.fault,
                tr.fault_link_str(),
            );
            let subject = kernel
                .mem
                .objects
                .get(cmd.primary)
                .map_or("", |s| s.label_str());
            let unix_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64);
            let episode = EpisodeRecord::new(subject, &receipt, tr, unix_ms);
            if let Err(e) = append_episode(&args.trace_log, &episode) {
                let _ = writeln!(std::io::stderr(), "episode log write failed: {e}");
            }
            if let Some(path) = &skill_memory {
                if let Err(e) = save_skills(path, kernel.mem.skills.entries()) {
                    let _ = writeln!(std::io::stderr(), "skill memory save failed: {e}");
                }
            }
        } else {
            if idle_ticks % 12 == 0 {
                backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
                kernel.mem.publish_to_shm(&bus);
            }
            idle_ticks = idle_ticks.wrapping_add(1);
            thread::sleep(Duration::from_millis(2));
        }
        if args.max_seconds > 0 && start.elapsed().as_secs() >= args.max_seconds {
            break;
        }
    }
    Ok(())
}
