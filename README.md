# Fulcrum

**Fulcrum** is a fast, safety-first manipulation kernel for agentic robotics.

Any coding agent or vision-language model (Claude Code, Gemini CLI, Codex, OpenAI, Anthropic, Google Gemini, or a local model) can see the workspace, discover unknown objects by sight, and run verified physical skills through clean MCP tools (`observe_world`, `capture_view`, `tag_object`, `carry`, `pick`, `place`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, `emergency_stop`, `get_trace`), while Fulcrum handles real RGB-D 3D memory, live translation/rotation tracking, whole-arm collision checks, and 1 kHz torque control locally.

---

## Core Design Principles

1. **Zero silent fallbacks.** Physical robots cannot guess when safety cannot be proven. Every trajectory is swept-volume checked across the full arm (including upper wrist housing, wide palm, live fingers, and held object) before any torque is sent. If a path is blocked, tracking is lost, force exceeds limits, or a stack would tip over, Fulcrum returns a typed `SafetyFault` and holds safely in gravity-compensated `SafeHold`.
2. **Zero hardcoded geometry or object poses.** Voxel resolution, safety margins, and CCD step sizes derive from sensor spacing and uncertainty (`SpatialConfig::derive_from_sensor`). Robot DoF (`1..=8`), wrist/palm capsules, and finger geometry are auto-extracted from the MuJoCo model (`mjModel`). In open-world mode (`--scene benchmark` or `--start-untagged`), the kernel starts with zero pre-registered object labels — unlabeled 3D clusters (`[1], [2], ...`) are projected onto live RGB cameras (`overhead_cam`, `wrist_cam`) so any VLM can discover and tag unknown objects on the fly.
3. **Zero HTTP, WebSocket, or UDP on the robot bus.** Agents talk to the 1 kHz Rust kernel over a POSIX `mmap` shared-memory blackboard (`fulcrum-shm` SeqLock + lock-free SPSC rings via `libfulcrum_shm.dylib` / `.so`). Cross-process Python reads take ~30–70 µs; native Rust reads take < 1 µs.
4. **System 2 absorbs live moves and rotations without waking the VLM.** Each tagged object gets a stable 64-bit `ObjectKey(class_hash, instance_id)`. If a human slides or rotates an object mid-task, System 2 re-locks its live 6D pose (`pos_world` + `quat_world`) in < 1 ms using ARM64 NEON SIMD, and orientation-aware grasps align the gripper automatically without asking the VLM to replan.
5. **Automatic blocker attribution and clearing.** If clutter blocks a grasp corridor, counterfactual ESDF masking identifies the exact blocking object (`FaultKind::BlockedBy`) and a free parking spot. With `allow_auto_clear=true`, Fulcrum parks the blocker aside and completes the task cleanly.

---

## Architecture

```
Claude Code / Gemini CLI / Codex / Any VLM (OpenAI, Anthropic, Gemini, local)
        │  stdio MCP (agent/mcp_server.py) or direct SDK (agent/run_agent.py)
        ▼
  Zero-Copy POSIX mmap Blackboard (crates/fulcrum-shm -> libfulcrum_shm.dylib)
  SeqLock snapshots (telemetry, objects, unlabeled clusters, traces) + lock-free SPSC rings
        │
        ├── System 2: Physical Memory (crates/fulcrum-memory, 60–200 Hz)
        │     ├── UnlabeledCluster discovery ([1], [2], ... from live 3D sensors)
        │     ├── ObjectRegistry (128 slots, ObjectKey = FNV-1a class_hash + instance_id)
        │     ├── SparseEsdf (sensor-derived voxel pitch + counterfactual masking)
        │     ├── SkillCache (object-local grasp offsets & slip-tuned force priors)
        │     ├── EpisodicDeltaLog (compact event ring for low-token VLM turns)
        │     └── LiveDisturbanceTracker (NEON OBB check + live 6D translation/rotation re-lock)
        │
        └── System 1: 1 kHz Manipulation Kernel (crates/fulcrum-control + crates/fulcrum-simd)
              ├── C11 + ARM64 NEON SIMD multi-capsule-vs-point-cloud & OBB kernels
              ├── SweptVerifier (continuous full-arm + wrist/palm + held-object CCD)
              ├── GlobalPlanner (DOF-generic nullspace DLS IK + RRT-Connect + shortcutting)
              ├── BlockerAnalyzer (counterfactual blocker diagnosis & parking synthesis)
              ├── GeometricFabricController (1 kHz operational-space torque + ESDF elbow repulsion)
              ├── MomentumObserver (1 kHz sensorless touchdown, jam & slip reflexes)
              ├── BimanualCoordinator (cross-arm swept clearance + coupled two-hand carry)
              └── Skills: pick (yaw-aligned), place, stack, flip, push, pour, pull_articulated, rearrange
        │
        ▼
  Direct MuJoCo C-API Backend (crates/fulcrum-mujoco/csrc/mj_bridge.c — DOF-generic, zero Python on control loop)
```

---

## Quick Start

### 1. Build and run all Rust tests (1 kHz MuJoCo physics)

```bash
cargo build --release
cargo test --release
```

What the Rust test suite verifies live in 1 kHz MuJoCo physics:
- Open-world untagged cluster discovery (`0` pre-registered labels -> `tag_object` -> human slides + rotates object `+36° -> -28°` -> wrist-aligned pick)
- Non-prehensile `push` for crates wider than the gripper jaws
- Compliant `pull_articulated` opening a rotated wooden drawer at unknown yaw (`+18°`)
- Physical `pour` transferring real liquid spheres from a hollow pitcher into a catching bowl
- Bimanual cross-arm swept collision guard and coupled two-hand carry
- Stable `stack`, hard `UnstableStack` refusal, physical 180° `flip`, strict `BlockedBy` attribution + auto-clear, and 6-DoF (`ur6`) compatibility

### 2. Start the 1 kHz daemon and live 60 FPS 3D viewer

Open-world benchmark scene (starts 100% untagged with rotated bar, wide crate, rotated wooden drawer, hollow pitcher with physical liquid spheres, and catching bowl):

```bash
./target/release/fulcrum_daemon \
  --robot panda \
  --scene benchmark \
  --realtime-scale 0.45 \
  --shm-path /tmp/fulcrum_bus.shm
```

Useful flags:
- `--robot panda | ur6 | capsule` (default: real 67-mesh 7-DoF Franka Emika Panda)
- `--scene benchmark | arena | stack | flip | blocker`
- `--perception rgbd | oracle` (`rgbd` uses calibrated pinhole depth cameras + C11/NEON robot-capsule masking + PCA clustering with zero ground-truth peeking)
- `--start-untagged` (force zero pre-registered labels on any scene)
- `--randomize-seed <N>` (randomize object XY positions and yaw orientations)

Watch live at 60 FPS on macOS:

```bash
PYTHONPATH=/Users/pawankumar/Projects/fulcrum mjpython -m agent.live_viewer \
  --shm-path /tmp/fulcrum_bus.shm --xml-path /tmp/fulcrum_scene.xml
```

Structured timing traces (`plan_us`, `tick_avg_us`, `tick_p99_us`, `ccd_checks`, per-stage wall/sim breakdown) are readable via MCP `get_trace` and appended to `/tmp/fulcrum_trace.jsonl`.

### 3. Connect Claude Code / Gemini CLI / Antigravity / Codex via MCP

```json
{
  "mcpServers": {
    "fulcrum": {
      "command": "python3",
      "args": ["-m", "agent.mcp_server", "--shm-path", "/tmp/fulcrum_bus.shm"],
      "cwd": "/Users/pawankumar/Projects/fulcrum"
    }
  }
}
```

Open-world loop from any VLM:
1. Call `capture_view(camera="overhead_cam")` (or `"wrist_cam"`) to see the live RGB image with `[1], [2], ...` badges on discovered 3D clusters.
2. Call `tag_object(cluster_id=..., label=...)` to name the objects you care about.
3. Call `pick`, `place`, `stack`, `flip`, `push`, `pour`, or `pull_articulated` — System 2 tracks them live even if moved or rotated.

### 4. Platform Adapters (`FulcrumShmAdapter`, `LiberoAdapter`) & Trace-Driven RSI

- **Platform adapters (`agent/platforms/`):** Unified `PlatformAdapter` + `RobotProfile` interface backed by Fulcrum's native C11/NEON RGB-D library (`libfulcrum_memory.dylib`). Includes `FulcrumShmAdapter` (local 1 kHz daemon) and `LiberoAdapter` (drop-in adapter for public LIBERO-Long / LIBERO-100 benchmarks on Franka Panda).
- **Trace-driven RSI (`agent/rsi/`):** Run randomized per-skill microbenchmarks backed by `CommandTrace` (`python -m agent.rsi.microbench --skill carry --seeds 0,1,2 --perception rgbd`) and evolve strategy prompts under strict safety & cost/success-rate gates (`RsiEvolutionLoop`).

### 5. Run all cross-process Python tests

```bash
pytest agent/tests/ -v
```
