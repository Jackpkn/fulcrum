# Fulcrum

**Fulcrum** lets any vision-language model or coding agent (Claude Code, Antigravity, Cursor, Gemini, GPT, or local models) control a robot arm through simple MCP tools while a fast Rust/C11 engine handles 3D perception, collision checking, tracking, and 1 kHz torque control locally.

The VLM decides *what* to do. Fulcrum handles *how* to move safely without hitting anything.

---

## Why Fulcrum Exists

Large VLMs are great at understanding messy scenes ("put the wide black bowl in the bottom drawer and shut it") and terrible at 1,000 Hz motor control and millimeter geometry.

Fulcrum splits the work cleanly into three layers:

1. **System 3 — Any Frozen VLM (0.1–2 Hz over MCP):** Looks at live overhead + wrist images with numbered `[1], [2], ...` Set-of-Mark badges, reads plain 3D scene facts (`alphabet_soup INSIDE basket`, `GRIPPER: EMPTY / OPEN`), tags objects once, and sends high-level skill plans (`carry`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, `execute_plan`).
2. **System 2 — Physical & Episodic Memory (60–200 Hz, Rust + C11/NEON over POSIX `mmap`):** Fuses calibrated multi-camera RGB-D (`agentview` + `wrist_cam`) into robot-free 3D point clouds with zero simulator ground-truth peeking. Splits touching objects across height cliffs and color plateaus, extracts 3D non-convex affordances (open cavities/rims, side handles, curved C-arc medial spines, wide thin-lip plate bevels, crumpled cloth ridges), tracks every tagged object with a 3D topple-invariant shape + RGB + contrast signature (`visual_sig`), and preserves object permanence across closed drawers and opaque containers (`STORED_INSIDE`).
3. **System 1 — 1 kHz Manipulation Kernel (Rust + C11/NEON + MuJoCo C-API / Physical Hardware):** Extracts exact robot link capsules (including wide wrist housings, palms, and sliding fingers), plans lateral C11/NEON obstacle detours (`BlockedBy` + auto-park-aside), refines final grasps with closed-loop `wrist_cam` depth servoing and spiral insertion search, runs 1 kHz operational-space torque control (single-arm or dual-arm bimanual), and enforces hardware velocity/heartbeat/drop-proof park guards.

### Hard Rules Built Into the Code
- **No silent fallbacks or fake defaults.** If a path is blocked, tracking is lost, jaws close on empty air (`GripperEmpty`), a stack would tip (`UnstableStack`), or a direction vector is invalid (`InvalidTarget`), Fulcrum stops and returns an explicit `SafetyFault`.
- **No hardcoded robot or table dimensions.** Joint count (`1..=8` DoF), link capsules, kinematic reach, finger opening limits, camera lists, and table height are discovered live from `mjModel` and depth data.
- **No HTTP, WebSocket, or UDP on the robot control bus.** Processes talk over a zero-copy POSIX shared-memory blackboard (`libfulcrum_shm`) with sub-millisecond reads.

---

## Repo Layout

```text
crates/
  fulcrum-types/    C-compatible structs, ObjectSlot (track_id + visual_sig), SafetyFault
  fulcrum-simd/     C11 + ARM64 NEON SIMD capsule-vs-cloud, OBB, and depth-unproject kernels
  fulcrum-shm/      Zero-copy POSIX mmap SeqLock + lock-free SPSC ring buffers
  fulcrum-memory/   Multi-view RGB-D clustering, 3D affordances, SparseEsdf, SkillCache, 3D re-ID
  fulcrum-control/  1 kHz torque controller, swept CCD, RRT-Connect, blocker clearing, skills
  fulcrum-mujoco/   Direct MuJoCo C-API backend (mj_bridge.c) + `fulcrum_daemon` binary
agent/
  shm_client.py     Zero-copy Python ctypes client for POSIX shared memory
  mcp_server.py     Stdio MCP server exposing single-arm, bimanual, and LIBERO tools
  bimanual_mcp.py   Dual-arm parallel, cross-workspace handoff, and coupled level carry over SHM
  libero_mcp.py     LIBERO-Long / LIBERO-100 MCP tool session
  platforms/        Unified PlatformAdapter (`FulcrumShmAdapter`, `LiberoAdapter`, `YcbRealAdapter`,
                    `HardwareRgbdArmAdapter`, `ycb_assets`, `affordance_grasps`, `wrist_servo`,
                    `planner_bridge`, NEON `arm_collision`)
  episodic_memory.py     Object permanence across closed containers (`STORED_INSIDE`) & demo rule inference
  scene_predicates.py    3D CONTAINMENT (`INSIDE`/`ON`/`BESIDE`/`ON_TABLE`/`HELD`) & stateless snapshots
  async_orchestrator.py  Event-driven async planner + delayed-plan reconciliation + fault flush
  plan_versioning.py     World-state plan stamps (pose + held/containment) and stale-plan detection
  benchmark_runner.py    Autonomous frozen-VLM Sync vs. Async benchmark harness (CSV + JSON)
  benchmark_stats.py     Per-task / aggregate success with Wilson intervals + contact-safety columns
  binomial_stats.py      Wilson score intervals and binomial tallies
  providers.py      Model-agnostic VLM clients (`agy`, OpenAI-compat, Anthropic, Gemini / Vertex)
  agy_provider.py   Persistent warm Antigravity (`agy`) CLI provider (zero cold-boot overhead)
  rsi/              Strategy + executable Python composite skill evolution (`code_rsi.py`,
                    `ycb_microbench.py`); AST validation + process sandbox with JSON-RPC adapter proxy
                    (`sandbox.py`, `sandbox_child.py`, `sandbox_gateway.py`); statistical retention
                    rule (`acceptance.py`)
  video_recorder.py Async 1.0x real-time H.264 MP4 recorder + live preview publisher
scripts/
  install_mcp.py    One-command MCP config generator/installer for Claude Code, Antigravity, Cursor
```

---

## Quick Start

### 1. Build and Test the Rust/C11 Kernel

```bash
cargo build --release
cargo test --release --workspace -- --test-threads=4
```

### 2. Run the Python Test Suite

```bash
PYTHONPATH=.:third_party/LIBERO .venv/bin/python -m pytest agent/tests -v
```

### 3. Start the 1 kHz Daemon (Pure RGB-D Depth Mode by Default)

```bash
./target/release/fulcrum_daemon \
  --robot panda \
  --scene benchmark \
  --realtime-scale 0.5 \
  --shm-path /tmp/fulcrum_bus.shm \
  --export-xml /tmp/fulcrum_scene.xml
```

Flags:
- `--robot panda | ur6 | capsule`
- `--scene benchmark | arena | stack | flip | blocker`
- `--perception rgbd | oracle` (default: `rgbd`, calibrated depth raycast with zero ground-truth peeking)
- `--start-untagged` / `--randomize-seed <N>`

Watch live at 60 FPS on macOS:

```bash
PYTHONPATH=. .venv/bin/mjpython -m agent.live_viewer \
  --shm-path /tmp/fulcrum_bus.shm --xml-path /tmp/fulcrum_scene.xml
```

### 4. Connect Claude Code, Antigravity, or Cursor in One Command

Print the ready-to-paste MCP config:

```bash
python3 scripts/install_mcp.py --client claude
```

Or install it directly into your client config (`claude`, `antigravity`, or `cursor`):

```bash
python3 scripts/install_mcp.py --client antigravity --write
```

### 5. Run the Autonomous Frozen-VLM Benchmark (Sync vs. Async)

```bash
PYTHONPATH=.:third_party/LIBERO .venv/bin/python -m agent.benchmark_runner \
  --suite libero_10 \
  --tasks 0,1,4,5 \
  --init-states 1,2,3 \
  --confidence 0.95 \
  --plan-pose-tolerance-m 0.01 \
  --modes sync,async \
  --backend agy \
  --model gemini-4-neon-low \
  --out-dir benchmarks
```

Results are written incrementally as normalized RFC 4180 CSV and JSON under `benchmarks/`: one row per
(task, init state, mode) episode plus a `_summary.csv` with per-task and aggregate success rates and
Wilson intervals at `--confidence`, and contact-free rates for episodes with an attached contact auditor.
`--plan-pose-tolerance-m` is the perception tracking tolerance beyond which a referenced object's motion
invalidates a queued async plan.

---

## Verified Results

All numbers below come from live runs on Apple Silicon (no mocked physics):

- **Rust 1 kHz physics, affordance & memory suite:** **29 / 29 passing** (open-world RGB-D cluster discovery, height-cliff & same-height color-plateau splitting, 3D open-cavity/side-handle/cloth-ridge affordances, 3D topple-invariant shape + RGB + contrast re-ID across 45 cm moves and 90° falls, identical-clone ambiguity refusal, 6-DoF & 7-DoF arms, 180° flip, unstable-stack refusal, blocker auto-clear, rotated drawer pull, physical bead pouring, bimanual cross-arm swept guard).
- **Python cross-process, hardware safety, bimanual, real-YCB & RSI suite:** **22 / 22 passing** (sub-ms POSIX SHM reads, dual-daemon `bimanual_parallel` execution & corridor conflict refusal, hardware joint-speed/heartbeat/drop-proof park guards, closed-container `STORED_INSIDE` permanence + demo sorting rule inference, lateral detour planning, AST-sandboxed executable composite skill RSI, real scanned YCB `google_16k` concentric plate stacking + curved banana waist grasping + rolling orange zero-drop containment, 3D containment predicates, 0–90° `SO(3)` wrist tilt, delayed-plan reconciliation, warm `agy` CLI provider).
- **Real 3D Laser-Scanned YCB (`google_16k`) Manipulation + Robota-RSI Consolidation (pure RGB-D, zero ground-truth peeking):** Verified across multi-seed random spawns/rotations on official Yale-CMU-Berkeley textured 3D scans (`029_plate` ×2 concentric ceramic nesting with `6.9–35.0 mm` XY alignment & closed-loop RGB-D hover centering, `011_banana` medial-spine waist grasping where the OBB center sits `32.4 mm` in empty air, and `017_orange` zero-drop dish touchdown at `0.0–0.1 mm/s` residual roll), raising consolidated composite skill success from **`0%` (`v0`) -> `100%` (`v1`)** (`videos/ycb_real_plate_stack_banana_orange_1x.mp4`).
- **Official `LIBERO-Long` (`libero_10`) with pure multi-view RGB-D perception:** **10 / 10 tasks verified (`env.check_success() == True`)**, including automatic 3D cavity/rim-grasp detection, complementary `agentview` + `wrist_cam` occlusion fusion, closed-loop `wrist_cam` XY servoing, and C11/NEON swept wrist-capsule clearance checks. Combined 10-task reel in `videos/fulcrum_libero_long_10of10_reel.mp4` and 1.0× real-time runs in `videos/libero_10_task_0_fast_1x.mp4` and `videos/libero_10_task_3_rim_async_1x.mp4`.
- **Autonomous Frozen-VLM on unseen `LIBERO-Long` `seed=1` (zero human help):**
  - Warm **`agy:gemini-4-neon-low`** solved **4 / 4 (`100%`)** unseen `LIBERO-Long` `seed=1` tasks (`Tasks 0, 1, 4, 5`) end-to-end (`official_check_success == True`), including `Task 4` where `yellow_white_mug` touches `plate` on spawn.
  - On jointly solved multi-object episodes, **Async** cut wall-clock latency by **1.34×–1.61×** and VLM tokens by **50.9%–57.6%** (`Task 0` on `gemini-4-argon`: `2` calls / `7,951` tokens -> `1` call / `3,905` tokens; `Task 1` on `gemini-3-flash-preview`: `39.4 s` / `9,495` tokens -> `24.5 s` / `4,029` tokens).
