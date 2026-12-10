# Fulcrum

**Fulcrum** lets any vision-language model or coding agent (Claude Code, Antigravity, Cursor, Gemini, GPT, or local models) control a robot arm through simple MCP tools while a fast Rust/C11 engine handles 3D perception, collision checking, tracking, and 1 kHz torque control locally.

The VLM decides *what* to do. Fulcrum handles *how* to move safely without hitting anything.

---

## Why Fulcrum Exists

Large VLMs are great at understanding messy scenes ("put the wide black bowl in the bottom drawer and shut it") and terrible at 1,000 Hz motor control and millimeter geometry.

Fulcrum splits the work cleanly into three layers:

1. **System 3 — Any Frozen VLM (0.1–2 Hz over MCP):** Looks at live overhead + wrist images with numbered `[1], [2], ...` Set-of-Mark badges, reads plain 3D scene facts (`alphabet_soup INSIDE basket`, `GRIPPER: EMPTY / OPEN`), tags objects once, and sends high-level skill plans (`carry`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, `execute_plan`).
2. **System 2 — Physical Memory (60–200 Hz, Rust + C11/NEON over POSIX `mmap`):** Converts calibrated RGB-D frames into robot-free 3D point clouds and object clusters with zero simulator ground-truth peeking. Tracks every tagged object with a persistent `track_id` and an 8-float shape + RGB signature (`visual_sig`) so objects re-lock automatically across 40+ cm human moves and 90° rotations without waking the VLM (and refuses safely if two identical objects are ambiguous).
3. **System 1 — 1 kHz Manipulation Kernel (Rust + C11/NEON + MuJoCo C-API):** Extracts exact robot link capsules (including wide wrist housings, palms, and sliding fingers) directly from `mjModel`, checks continuous swept-volume clearance before sending any torque, runs 1 kHz operational-space torque control with velocity dead-reckoning for moving targets, and stops immediately on contact jams, slips, or empty grasps.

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
  fulcrum-memory/   RGB-D clustering, SparseEsdf, SkillCache, global RGB+shape re-ID, C-ABI dylib
  fulcrum-control/  1 kHz torque controller, swept CCD, RRT-Connect, blocker clearing, skills
  fulcrum-mujoco/   Direct MuJoCo C-API backend (mj_bridge.c) + `fulcrum_daemon` binary
agent/
  shm_client.py     Zero-copy Python ctypes client for POSIX shared memory
  mcp_server.py     Stdio MCP server exposing native robot skills + LIBERO tools
  libero_mcp.py     LIBERO-Long / LIBERO-100 MCP tool session
  platforms/        Unified PlatformAdapter (`FulcrumShmAdapter`, `LiberoAdapter`, NEON `arm_collision`)
  scene_predicates.py    3D CONTAINMENT (`INSIDE`/`ON`/`BESIDE`/`ON_TABLE`/`HELD`) & stateless snapshots
  async_orchestrator.py  Event-driven async planner + delayed-plan reconciliation + fault flush
  benchmark_runner.py    Autonomous frozen-VLM Sync vs. Async benchmark harness (CSV + JSON)
  providers.py      Model-agnostic VLM clients (OpenAI-compat, Anthropic, Gemini / Vertex)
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
  --init-state 1 \
  --modes sync,async \
  --backend gemini \
  --model gemini-3-flash-preview \
  --out-dir benchmarks
```

Results are written incrementally as normalized RFC 4180 CSV and JSON under `benchmarks/`.

---

## Verified Results

All numbers below come from live runs on Apple Silicon (no mocked physics):

- **Rust 1 kHz physics & memory suite:** **25 / 25 passing** (open-world RGB-D cluster discovery, 40+ cm shape + RGB global re-ID, identical-clone ambiguity refusal, 6-DoF & 7-DoF arms, 180° flip, unstable-stack refusal, blocker auto-clear, rotated drawer pull, physical bead pouring, bimanual cross-arm swept guard).
- **Python cross-process & orchestration suite:** **13 / 13 passing** (sub-ms POSIX SHM reads, stdio MCP JSON-RPC, 3D containment predicates, 0–90° `SO(3)` wrist tilt, delayed-plan reconciliation, fault-interrupt queue flush, RGB `visual_sig` separation).
- **Official `LIBERO-Long` (`libero_10`) with pure RGB-D perception:** **10 / 10 tasks verified (`env.check_success() == True`)**, including automatic obstacle-free rim-grasp + lever-arm compensation on wide bowls and C11/NEON swept wrist-capsule clearance checks. Combined 10-task reel in `videos/fulcrum_libero_long_10of10_reel.mp4` and 1.0× real-time runs in `videos/libero_10_task_0_fast_1x.mp4` and `videos/libero_10_task_3_rim_async_1x.mp4`.
- **Autonomous Frozen-VLM Sync vs. Async on unseen `LIBERO-Long` `seed=1` (zero human help):**
  - On jointly solved multi-object episodes, **Async** cut wall-clock latency by **1.34×–1.61×** and VLM tokens by **50.9%–57.6%** (`Task 0` on `gemini-4-argon`: `2` calls / `7,951` tokens -> `1` call / `3,905` tokens; `Task 1` on `gemini-3-flash-preview`: `39.4 s` / `9,495` tokens -> `24.5 s` / `4,029` tokens).
  - Across all 4 unseen tasks (`0, 1, 4, 5` on `gemini-3-flash-preview`, `benchmarks/libero_10_seed1_sync_vs_async.csv`), Async was faster overall (`38.9 s` vs. `46.0 s` mean wall time) while Sync had higher zero-shot success (`50%` vs. `25%`), matching the speed-vs-accuracy trade-off reported in ARP-Agent.
