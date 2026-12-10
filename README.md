# Fulcrum

**Fulcrum** is a fast, safety-first manipulation kernel for agentic robotics.

Any coding agent or vision-language model (Claude Code, Gemini CLI, Codex, OpenAI, Anthropic, Google Gemini, or a local model) can control a physical robot through a small set of clean tools (`observe_world`, `pick`, `place`, `stack`, `flip`, `emergency_stop`), while Fulcrum handles 3D memory, live disturbance tracking, collision-free motion, and 1 kHz force control locally.

---

## Core Design Principles

1. **Zero silent fallbacks.** Physical robots cannot guess when safety cannot be proven. Every trajectory is continuously swept-volume checked before a single torque is sent. If a path is blocked, tracking is lost, force exceeds limits, or a stack would tip over, Fulcrum returns a typed `SafetyFault` and holds safely in gravity-compensated `SafeHold`.
2. **Zero hardcoded geometry numbers.** Spatial voxel resolution, swept clearance margins, and CCD step sizes are derived from sensor spacing and tracking uncertainty (`SpatialConfig::derive_from_sensor`). Joint limits, torque limits, and link collision capsules come directly from the robot model (`RobotSpec`).
3. **Zero HTTP, WebSocket, or UDP on the robot bus.** Agents talk to the 1 kHz Rust kernel over a POSIX `mmap` shared-memory blackboard (`fulcrum-shm` SeqLock + lock-free SPSC rings, loaded via `libfulcrum_shm.dylib` / `.so`). Cross-process Python reads take ~26 µs; native Rust reads take < 1 µs.
4. **System 2 absorbs physical disturbances without waking the VLM.** Each object gets a stable 64-bit `ObjectKey(class_hash, instance_id)` once. If someone slides an object across the table mid-task, System 2 re-locks it in < 1 ms using ARM64 NEON SIMD and bends the active motion without asking the VLM to replan.
5. **Automatic blocker attribution and clearing.** If clutter blocks a grasp corridor, counterfactual ESDF masking identifies the exact blocking object (`FaultKind::BlockedBy`) and a free parking spot. With `allow_auto_clear=true`, Fulcrum parks the blocker aside and completes the original command cleanly.

---

## Architecture

```
Claude Code / Gemini CLI / Codex / Any VLM (OpenAI, Anthropic, Gemini, local)
        │  stdio MCP (agent/mcp_server.py) or direct SDK (agent/run_agent.py)
        ▼
  Zero-Copy POSIX mmap Blackboard (crates/fulcrum-shm -> libfulcrum_shm.dylib)
  SeqLock snapshots + lock-free SPSC command & receipt rings (~26 us Python, <1 us Rust)
        │
        ├── System 2: Physical Memory (crates/fulcrum-memory, 60–200 Hz)
        │     ├── ObjectRegistry (128 fixed slots, ObjectKey = FNV-1a class_hash + instance_id)
        │     ├── SparseEsdf (sensor-derived voxel pitch + counterfactual masking)
        │     ├── SkillCache (object-local grasp offsets & slip-tuned force priors)
        │     ├── EpisodicDeltaLog (compact event ring for low-token VLM turns)
        │     └── LiveDisturbanceTracker (NEON OBB check + zero-VLM re-locking)
        │
        └── System 1: 1 kHz Manipulation Kernel (crates/fulcrum-control + crates/fulcrum-simd)
              ├── C11 + ARM64 NEON SIMD capsule-vs-point-cloud & OBB kernels
              ├── SweptVerifier (continuous multi-link + held-capsule CCD)
              ├── GlobalPlanner (7-DoF nullspace DLS IK + RRT-Connect + shortcutting)
              ├── BlockerAnalyzer (counterfactual blocker diagnosis & parking synthesis)
              ├── GeometricFabricController (1 kHz operational-space torque + ESDF elbow repulsion)
              ├── MomentumObserver (1 kHz sensorless touchdown, jam & slip reflexes)
              └── Skills: pick, place, stack (CoM stability gate), flip (verified 180°), rearrange
        │
        ▼
  Direct MuJoCo C-API Backend (crates/fulcrum-mujoco/csrc/mj_bridge.c — zero Python on control loop)
```

---

## Quick Start

### 1. Build and run all Rust tests (including 1 kHz MuJoCo physics)

```bash
cargo build --release
cargo test --release
```

What the Rust suite verifies live in 1 kHz MuJoCo rigid-body physics:
- Stable stacking (`top_cube` physically resting on `base_block`)
- Unstable stack refusal (`wide_slab` on `narrow_peg` -> hard `FaultKind::UnstableStack`)
- Physical 180° flip (verified against MuJoCo's actual rigid-body quaternion)
- Live human disturbance re-locking with zero VLM calls
- Cluttered scene strict `BlockedBy(tall_blocker)` refusal, followed by automatic park-aside and target pick
- ARM64 NEON SIMD distance/OBB kernels and sub-microsecond SHM ring roundtrips

### 2. Start the 1 kHz daemon (and optional live 3D viewer)

```bash
./target/release/fulcrum_daemon --robot panda --scene arena --realtime-scale 0.5 --shm-path /tmp/fulcrum_bus.shm
```

Available robot presets: `panda` (real 67-mesh 7-DoF Franka Emika Panda Menagerie robot, default), `ur6` (6-DoF industrial arm with zero null-space), `capsule` (lightweight 7-DoF).
Available scene presets: `arena` (all 5 objects: stack pair + flip brick + blocker pair), `stack`, `flip`, `blocker`.
Structured flight-recorder traces are stored in shared memory (`get_trace` MCP tool) and appended to `/tmp/fulcrum_trace.jsonl`.

To watch the robot move live at 60 FPS in an interactive 3D MuJoCo window (macOS):

```bash
PYTHONPATH=/Users/pawankumar/Projects/fulcrum mjpython -m agent.live_viewer \
  --shm-path /tmp/fulcrum_bus.shm --xml-path /tmp/fulcrum_scene.xml
```

### 3. Connect Claude Code / Gemini CLI / Codex via MCP

Point your MCP client configuration at the stdio MCP server:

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

### 4. Or run any VLM directly (model-agnostic)

```bash
# OpenAI / OpenAI-compatible / local vLLM or Ollama
OPENAI_API_KEY=... python3 -m agent.run_agent --provider openai --model gpt-5.4 --goal "stack top_cube on base_block"

# Anthropic Claude
ANTHROPIC_API_KEY=... python3 -m agent.run_agent --provider anthropic --model claude-sonnet-4-6 --goal "flip brick_a"

# Google Gemini
GEMINI_API_KEY=... python3 -m agent.run_agent --provider gemini --model gemini-3-flash-preview --goal "pick target_cube"
```

### 5. Run cross-process Python SHM + MCP tests

```bash
pytest agent/tests/test_shm_and_mcp.py -v
```
