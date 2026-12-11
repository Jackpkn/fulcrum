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
  fulcrum-mcp/      Native Rust stdio MCP server (`fulcrum_mcp`) over zero-copy SHM & bimanual
evals/
  shm_client.py     Zero-copy POSIX SHM Python reader for traces, camera rendering, and tests
  camera_sensor.py  Set-of-Mark offscreen RGB renderer invoked by `fulcrum_mcp` `capture_view`
  scene_sync.py     POSIX SHM -> MuJoCo XML state sync for `camera_sensor.py` & `live_viewer.py`
  live_viewer.py    Optional standalone 60 FPS interactive MuJoCo viewer over POSIX SHM
  binomial_stats.py Wilson score intervals and binomial tallies
  rsi/              Trace-driven Rust SHM microbench (`microbench.py`) & strategy loop
  tests/            Live cross-process Rust `fulcrum_daemon` & `fulcrum_mcp` integration tests
scripts/
  install_mcp.py    One-command MCP config generator/installer for Claude Code, Antigravity, Cursor
```

---

## Quick Start

### 1. Build and Test the Rust/C11 Kernel & Native MCP Server

```bash
cargo build --release
cargo test --release --workspace -- --test-threads=4
```

### 2. Run the Cross-Process SHM & Native MCP Integration Suite

```bash
PYTHONPATH=. .venv/bin/python -m pytest evals/tests -v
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
PYTHONPATH=. .venv/bin/mjpython -m evals.live_viewer \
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

---

## Verified Results

All numbers below come from live runs on Apple Silicon (no mocked physics):

- **Rust 1 kHz physics, affordance, memory & native MCP suite:** **36 / 36 passing** (native `fulcrum_mcp` stdio JSON-RPC over SHM, open-world RGB-D cluster discovery, height-cliff & same-height color-plateau splitting, 3D open-cavity/side-handle/cloth-ridge affordances, 3D topple-invariant shape + RGB + contrast re-ID across 45 cm moves and 90° falls, identical-clone ambiguity refusal, 6-DoF & 7-DoF arms, 180° flip, unstable-stack refusal, blocker auto-clear, rotated drawer pull, physical bead pouring, bimanual cross-arm swept guard).
- **Cross-process SHM, RGB-D daemon, bimanual MCP & RSI integration suite:** **8 / 8 passing** (sub-ms POSIX SHM reads, live `fulcrum_mcp` binary single-arm + dual-daemon `bimanual_parallel` execution & corridor conflict refusal, pure DepthRaycast `carry` dry-run refusal with `tick_count=0`, open-world `capture_view` + `tag_object` + `push` + `pull_articulated` + `pour` + rotated `pick`, trace-driven `carry` microbench & strategy safety gate).
