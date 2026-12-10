//! Standalone real-time Fulcrum Kernel Daemon over zero-copy POSIX `mmap` shared memory.
//! Any external Agent / MCP server (Claude Code, Gemini CLI, GPT, Python SDK) attaches directly
//! to `--shm-path` with sub-microsecond latency — zero HTTP, zero WebSockets, zero UDP.

use clap::Parser;
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::{MujocoBackend, SceneObjectSpec, default_kernel_config};
use fulcrum_shm::ShmBus;
use fulcrum_types::MaterialClass;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "fulcrum-daemon", about = "Fulcrum 1 kHz Robotics Kernel over Zero-Copy Shared Memory")]
struct Args {
    /// Path to POSIX memory-mapped Blackboard file.
    #[arg(long, default_value = "/tmp/fulcrum_bus.shm")]
    shm_path: PathBuf,
    /// Optional scene preset: stack | flip | blocker | arena
    #[arg(long, default_value = "arena")]
    scene: String,
    /// Path to export exact MJCF XML for live 3D viewer sync.
    #[arg(long, default_value = "/tmp/fulcrum_scene.xml")]
    export_xml: PathBuf,
    /// Real-time pacing scale (0.0 = max speed, 1.0 = 1x real-time, 0.5 = 2x speed).
    #[arg(long, default_value_t = 0.0)]
    realtime_scale: f64,
    /// Maximum runtime seconds (0 = run until Ctrl-C).
    #[arg(long, default_value_t = 0)]
    max_seconds: u64,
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
            },
            SceneObjectSpec {
                name: "target_cube".into(),
                pos: [0.46, -0.165, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.95, 0.78, 0.15, 1.0],
            },
            SceneObjectSpec {
                name: "brick_a".into(),
                pos: [0.46, 0.02, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.92, 0.45, 0.16, 1.0],
            },
            SceneObjectSpec {
                name: "top_cube".into(),
                pos: [0.46, 0.14, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.24, 0.22, 1.0],
            },
            SceneObjectSpec {
                name: "base_block".into(),
                pos: [0.46, 0.25, 0.025],
                half_extents: [0.042, 0.042, 0.025],
                mass_kg: 0.40,
                rgba: [0.20, 0.68, 0.42, 1.0],
            },
        ],
        "flip" => vec![SceneObjectSpec {
            name: "brick_a".into(),
            pos: [0.46, 0.0, 0.025],
            half_extents: [0.028, 0.028, 0.025],
            mass_kg: 0.14,
            rgba: [0.85, 0.30, 0.20, 1.0],
        }],
        "blocker" => vec![
            SceneObjectSpec {
                name: "tall_blocker".into(),
                pos: [0.46, -0.056, 0.085],
                half_extents: [0.032, 0.032, 0.085],
                mass_kg: 0.16,
                rgba: [0.22, 0.55, 0.85, 1.0],
            },
            SceneObjectSpec {
                name: "target_cube".into(),
                pos: [0.46, 0.015, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.25, 0.22, 1.0],
            },
        ],
        _ => vec![
            SceneObjectSpec {
                name: "base_block".into(),
                pos: [0.48, 0.14, 0.025],
                half_extents: [0.045, 0.045, 0.025],
                mass_kg: 0.35,
                rgba: [0.22, 0.62, 0.42, 1.0],
            },
            SceneObjectSpec {
                name: "top_cube".into(),
                pos: [0.46, -0.14, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.28, 0.20, 1.0],
            },
        ],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let objs = scene_objects(&args.scene);
    let mut backend = MujocoBackend::new(&objs, 0.001)?;
    backend.set_realtime_scale(args.realtime_scale);
    std::fs::write(&args.export_xml, backend.model_xml())?;
    let cfg = default_kernel_config(backend.spec().clone())?;
    let mut kernel = ManipulationKernel::new(cfg, 42)?;

    // Register initial objects with per-class instance IDs (starting at 1 per class).
    let now_ns = backend.state().timestamp_ns;
    let mut per_class_count: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
    for o in &objs {
        let ch = fulcrum_types::class_hash(&o.name);
        let inst = per_class_count.entry(ch).or_insert(0);
        *inst += 1;
        let _ = kernel.mem.objects.upsert_object(
            &o.name,
            *inst,
            [o.pos[0] as f32, o.pos[1] as f32, o.pos[2] as f32],
            [1.0, 0.0, 0.0, 0.0],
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

    println!(
        "fulcrum-daemon ready | scene={} | shm={} | xml={} | pace={:.2}x | dof={} | voxel={:.4}m | neon={}",
        args.scene,
        args.shm_path.display(),
        args.export_xml.display(),
        args.realtime_scale,
        backend.spec().dof,
        kernel.cfg.spatial.voxel_size_m,
        fulcrum_simd::has_neon_simd(),
    );

    let start = std::time::Instant::now();
    loop {
        if let Some(cmd) = bus.pop_command() {
            let receipt = kernel.execute_command(&mut backend, cmd, Some(&bus));
            println!(
                "cmd={} op={} ok={} auto_clear={} duration={}us fault={}",
                receipt.cmd_id,
                cmd.op,
                receipt.ok,
                receipt.auto_cleared_blocker,
                receipt.duration_us,
                receipt.fault
            );
        } else {
            backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
            kernel.mem.publish_to_shm(&bus);
            thread::sleep(Duration::from_millis(5));
        }
        if args.max_seconds > 0 && start.elapsed().as_secs() >= args.max_seconds {
            break;
        }
    }
    Ok(())
}
