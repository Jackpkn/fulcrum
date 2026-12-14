# Fulcrum

Fulcrum lets any vision-language model or coding agent (Claude Code, Antigravity, Cursor, Gemini, or GPT) control a robot arm through simple MCP tools, while a native Rust and C engine runs 3D vision, memory, collision checking, and 1,000 Hz motor control locally.

The AI decides what needs to happen (for example, "stack the top cube on the base block"). Fulcrum handles how to move safely without hitting clutter, dropping objects, or guessing.

## What Fulcrum Can Do

| Capability | How it works |
| --- | --- |
| Open-world perception | Unprojects depth cameras into numbered 3D clusters (`[1]`, `[2]`) and Set-of-Mark PNG views (`capture_view`) without peeking at simulator labels |
| Single-arm skills | `pick`, `place`, `carry`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, `execute_plan` |
| Dual-arm coordination | `bimanual_parallel`, `bimanual_handoff`, and `bimanual_coupled_carry` across two shared-memory buses with cross-arm swept guards |
| Asynchronous execution | `submit`, `status`, and `cancel` let the AI think while the arm moves, with live world reconciliation before each step |
| Human disturbance recovery | Re-locks onto bumped, slid, or knocked-over objects via 3D shape and color signatures without waking the AI |
| Honest safety faults | Stops and reports typed faults (`BlockedBy`, `UnreachablePose`, `TrackingLost`, `GripperEmpty`, `UnstableStack`, `SweptCollision`, `Cancelled`) instead of falling back silently |

## How It Works

### 1. Native MCP over zero-copy shared memory

The AI talks to [fulcrum_mcp](crates/fulcrum-mcp/src/main.rs) over standard stdio JSON-RPC (`observe_world`, `capture_view`, `tag_object`, skills, async jobs, `get_trace`, `get_harness_report`, and `emergency_stop`).

Processes do not use HTTP, WebSockets, or UDP on the robot bus. Telemetry, object slots, clusters, commands, and execution traces move directly between `fulcrum_mcp` and `fulcrum_daemon` through lock-free POSIX shared memory (`crates/fulcrum-shm`).

### 2. How asynchronous task handling works

Skill calls can run synchronously or asynchronously via [jobs.rs](crates/fulcrum-mcp/src/jobs.rs):

- **Think while moving:** `submit` accepts `{skill, args}` or `{steps: [...]}` and returns a `job_id` right away while a background worker executes the steps in order.
- **Inspect or stop mid-flight:** `status` reports `queued`, `running`, `succeeded`, `failed`, or `cancelled` along with completed step receipts. `cancel` halts the current motion within one control tick via the shared-memory cancel flag and drops the remaining steps. `emergency_stop` bypasses the queue and cancels everything issued before it.
- **Per-step live world reconciliation:** Before every step (in both `submit` jobs and `execute_plan`), Fulcrum re-reads live world state and skips any step whose postcondition already holds (for example, `pick` of an already-held object, or `carry` / `stack` already `ON` or `INSIDE` the target). A plan built from an older observation will not redo or undo completed progress.
- **Stall safety:** Atomic bus-wide command IDs keep ring order matched to command order, and receipt polling checks the SeqLock and returns `BusStalled` cleanly instead of hanging if the daemon exits mid-update.

### 3. How the smart memory layer works

Physical working memory lives in Rust (`crates/fulcrum-memory`) and updates continuously at 60 to 200 Hz:

- **Disturbance and re-ID tracking (`LiveDisturbanceTracker`):** Every tagged object keeps a size-sorted 3D shape plus RGB appearance signature (`visual_sig`), so even an upright can knocked flat on its side matches its fingerprint. If a human moves or rotates an object mid-task, Rust re-locks onto it automatically without calling the AI again. If an object disappears past `tracking_max_age_ns`, it marks `TrackingLost` and refuses to grab empty air.
- **3D voxel map and shadow memory (`SparseEsdf` and `VisibilityGrid`):** Tracks which 3D grid cubes belong to which object (so fingers can touch a target while dodging everything else) and keeps unseen shadows behind obstacles off-limits until another camera sees inside and carves them free. Occluded tagged objects stay stamped in the map so the arm does not smash through hidden obstacles.
- **Persistent skill memory (`SkillCache`):** Stores per-class grasp mode, learned grip force, approach clearance, and success/slip/jam counts. With `--skill-memory` (default `~/.fulcrum/skills.json`), learned grasp priors are saved atomically and restored when `fulcrum_daemon` restarts.
- **Episode event log (`EpisodicDeltaLog`):** Keeps a ring buffer of state transitions and writes JSONL command traces for diagnosis.

### 4. How the self-improvement loop (RSI) works

Fulcrum improves physical reliability in a closed measure-diagnose-tighten cycle without training model weights:

1. **Score under disturbance:** `cargo test --release -p fulcrum-mujoco --test disturbance_matrix -- --nocapture` moves objects while the AI is thinking and mid-skill (during approach, grasp, and carry). It fails on any silent failure and enforces a `MIN_ADAPTED` score ratchet (24/32 adapted; the remaining 8 are out of reach and fault honestly).
2. **Diagnose failure clusters:** `fulcrum_daemon --report` (or the `get_harness_report` MCP tool) reads the persistent episode JSONL trace log and ranks `(skill, fault, link, failing stage)` failure clusters plus in-skill retries.
3. **Update and ratchet:** Fix the failing skill or perception stage, verify the full Rust suite and `object_zoo` / `disturbance_matrix` benchmarks pass, persist updated priors in `--skill-memory`, and raise the score ratchet.

### 5. Whole-arm planning and 1 kHz safety shield (`crates/fulcrum-control`)

- **Pre-checks before moving:** `pick` and `carry` check reachability and clear approach poses before applying motor torque.
- **Multi-link RRT-Connect and swept verification:** Plans C-space paths for every robot link, wide wrist housing, fingers, and held payload, checking swept capsules via C11/NEON SIMD (`crates/fulcrum-simd`) so thin obstacles cannot tunnel between steps.
- **1 kHz torque control and brake shield:** Every millisecond, `fabric.rs` drives torques toward the target while nudging the elbow away from obstacles, `shield.rs` checks that the arm can still brake to a full stop collision-free before accepting each torque tick, and `observer.rs` estimates external forces from joint motion to feel contact, drawer end stops, and slip with no F/T sensor.

## Everyday Objects Benchmark

`cargo test --release -p fulcrum-mujoco --test object_zoo -- --nocapture` runs depth-only perception and skills on primitive stand-ins for everyday objects (every case either succeeds or faults honestly):

| Object (stand-in) | pick | carry | push | stack | First failure to fix |
| --- | --- | --- | --- | --- | --- |
| Cube (box) | pass | pass | fail (ForceLimit) | - | push contact force limit too tight |
| Orange (sphere r=3.7 cm) | pass | fail (rolls after release) | fail (rolls past goal) | - | release and push strategy for rolling objects |
| Lime (sphere r=2.4 cm) | fail (TrackingLost) | fail | - | - | small objects drop out of tracking |
| Banana (lying capsule) | fail (GripperEmpty) | fail (SweptCollision) | fail (off goal) | - | grasp round sections at centerline height |
| Soda can (cylinder) | fail (ForceLimit) | fail | - | - | tall-cylinder grasp height and contact |
| Dinner plate (22 cm) | fail (too wide) | - | fail (SweptCollision) | fail | needs an edge or slide-to-edge grasp skill |
| Saucer (1.2 cm thin) | fail (clearance) | - | - | fail | flat-object pinch grasp |

Not yet supported on `main`: deformables (cloth folding) and physical hardware drivers (implement `RobotBackend` for your robot).

## Getting Started

### 1. Build and test the workspace

```bash
cargo build --release --workspace
cargo test --release --workspace -- --test-threads=4
```

### 2. Start the 1 kHz daemon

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
- `--perception rgbd | oracle` (`rgbd` uses calibrated depth raycasting with no ground-truth peeking)
- `--start-untagged` and `--randomize-seed <N>`
- `--trace-log <path>` (default `/tmp/fulcrum_trace.jsonl`)
- `--skill-memory <path>` (default `~/.fulcrum/skills.json`, pass `""` to disable)
- `--report` print failure clusters from `--trace-log` and exit

### 3. Connect an MCP client

Print or install the MCP config for `claude`, `antigravity`, or `cursor`:

```bash
python3 scripts/install_mcp.py --client claude
python3 scripts/install_mcp.py --client antigravity --write
```
