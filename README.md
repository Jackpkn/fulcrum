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
  fulcrum-mujoco/   Direct MuJoCo C-API backend (`mj_bridge.c`, `mj_viewer.c`) + `fulcrum_daemon` binary
  fulcrum-mcp/      Native Rust stdio MCP server (`fulcrum_mcp`) with native Set-of-Mark `capture_view`,
                    bimanual coordination over SHM, and cross-process E2E tests (`tests/e2e_daemon_mcp.rs`)
scripts/
  install_mcp.py    One-command MCP config generator/installer for Claude Code, Antigravity, Cursor
```

---

## Quick Start

### 1. Build and Test the Pure Rust/C11 Workspace

```bash
cargo build --release --workspace
cargo test --release --workspace -- --test-threads=4
```

### 2. Start the 1 kHz Daemon (Pure RGB-D Depth Mode by Default)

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
- `--trace-log <path>` episode log, one JSON line per command (default `/tmp/fulcrum_trace.jsonl`)
- `--skill-memory <path>` learned per-object grasp priors, persisted across restarts (default `~/.fulcrum/skills.json`, `""` disables)
- `--report` print the failure report from `--trace-log` and exit

### 3. Connect Claude Code, Antigravity, or Cursor in One Command

Print the ready-to-paste MCP config:

```bash
python3 scripts/install_mcp.py --client claude
```

Or install it directly into your client config (`claude`, `antigravity`, or `cursor`):

```bash
python3 scripts/install_mcp.py --client antigravity --write
```

---

## Async Control: Think While the Arm Moves

Skill tools block until the motion finishes. To keep reasoning while the robot moves, use:

- `submit` — `{skill, args}` or `{steps: [...]}`; returns a `job_id` immediately.
- `status` — `queued | running | succeeded | failed | cancelled`, current step, per-step receipts.
- `cancel` — stops the motion in flight within one control tick and holds; drops remaining steps.

Before every step (in `submit` jobs and `execute_plan`) the live world is re-checked and steps whose
goal already holds are skipped (`pick` of an already-held object, `carry`/`stack` already ON/INSIDE
the target), so a plan made from a stale observation does not redo or undo work. `emergency_stop`
bypasses the queue and cancels everything issued before it.

## Self-Improvement Loop

1. **Score:** `cargo test --release -p fulcrum-mujoco --test disturbance_matrix -- --nocapture`
   moves objects while the VLM is thinking and mid-skill (approach, grasp, carry). It fails on any
   silent failure (a success receipt the simulator disagrees with) and on a score below the
   `MIN_ADAPTED` ratchet (currently 24/32; the other 8 are out of reach and must fault honestly).
2. **Diagnose:** `fulcrum_daemon --report` (or the `get_harness_report` MCP tool) ranks failure
   clusters `(skill → fault, link, failing stage)` from the persistent episode log.
3. **Improve** the harness, keep the change only if the suite stays green, then raise `MIN_ADAPTED`.

Per-object grasp learning (`SkillCache`) persists in `--skill-memory`, so experience survives restarts.

## Everyday Objects: Current Capability (honest)

`cargo test --release -p fulcrum-mujoco --test object_zoo -- --nocapture` drives depth-only
perception + skills on primitive stand-ins for real objects. Every case either succeeds or stops
with a typed fault (zero silent failures); `MIN_SUCCEEDED` ratchets the score.

| object (stand-in) | pick | carry | push | stack | first failure to fix |
|---|---|---|---|---|---|
| cube (box) | ✅ | ✅ | ✗ ForceLimit | – | push contact force limit too tight |
| orange (sphere r=3.7 cm) | ✅ | ✗ rolls after release | ✗ rolls past goal | – | release/push strategy for rolling objects |
| lime (sphere r=2.4 cm) | ✗ TrackingLost | ✗ | – | – | small objects drop out of tracking |
| banana (lying capsule) | ✗ GripperEmpty | ✗ SweptCollision | ✗ off goal | – | grasp round sections at centerline height |
| soda can (cylinder) | ✗ ForceLimit | ✗ | – | – | tall-cylinder grasp height / contact |
| dinner plate (22 cm) | ✗ too wide | – | ✗ SweptCollision | ✗ | needs an edge/slide-to-edge grasp skill |
| saucer (1.2 cm thin) | ✗ clearance | – | – | ✗ | flat-object pinch grasp |

Not supported yet: deformables (cloth folding needs a cloth simulation, cloth state estimation
and fold/bimanual primitives) and real hardware (implement `RobotBackend` for the arm).

---

## Verified Results

All numbers below come from live runs on Apple Silicon (no mocked physics):

- **Rust 1 kHz physics, affordance, memory & native MCP workspace:** **48 / 48 passing** (everyday-object zoo with zero silent failures, unstacking, human-disturbance matrix 24/32 adapted with zero silent failures, async submit/status/cancel with plan reconciliation, skill memory surviving daemon restart, native `fulcrum_mcp` stdio JSON-RPC over SHM, native C11/Rust Set-of-Mark `capture_view`, dual-daemon `bimanual_parallel` execution & `SweptCollision` refusal, pure DepthRaycast `carry` dry-run refusal with `tick_count=0`, open-world RGB-D cluster discovery, height-cliff & same-height color-plateau splitting, 3D open-cavity/side-handle/cloth-ridge affordances, 3D topple-invariant shape + RGB + contrast re-ID across 45 cm moves and 90° falls, identical-clone ambiguity refusal, 6-DoF & 7-DoF arms, 180° flip, unstable-stack refusal, blocker auto-clear, rotated drawer pull, physical bead pouring).
