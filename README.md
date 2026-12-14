# Fulcrum

Fulcrum lets any pretrained vision-language model or coding agent (Claude Code, Antigravity, Cursor, Gemini, or GPT) control a robot arm through simple MCP tools, while a native Rust and C engine runs 3D vision, memory, collision checking, and 1,000 Hz motor control locally without training model weights.

The AI decides what needs to happen. Fulcrum handles how to move safely, track changes, recover from disturbances, and verify physical results.

## Live Demos

Two-arm bottle opening (left arm holds the bottle steady against spin while the right arm ratchets the cap and sets it down clear):

<video src="videos/open_bottle/two_arm_success.mp4" controls autoplay loop muted playsinline width="100%"></video>

LIBERO-Long 10-task benchmark reel with pure RGB-D perception:

<video src="videos/fulcrum_libero_long_10of10_reel.mp4" controls autoplay loop muted playsinline width="100%"></video>

Scanned YCB manipulation (concentric ceramic plate stacking, curved banana waist grasp, zero-drop rolling orange):

<video src="videos/ycb_real_plate_stack_banana_orange_1x.mp4" controls autoplay loop muted playsinline width="100%"></video>

Open-world pure RGB-D tabletop benchmark (`fulcrum_daemon`: unknown depth cluster discovery, push, rotated drawer pull, pour, rotated pick):

<video src="videos/fulcrum_panda_rgbd_benchmark.mp4" controls autoplay loop muted playsinline width="100%"></video>

## Tasks and Capabilities

| Task | How Fulcrum handles it | Demo |
| --- | --- | --- |
| Dual-arm coordination | Runs `bimanual_parallel`, `bimanual_handoff`, and `bimanual_coupled_carry` with cross-arm swept guards; two-arm bottle unscrewing holds bottle preload while turning the cap | [two_arm_success.mp4](videos/open_bottle/two_arm_success.mp4) |
| Long-horizon tabletop tasks | Discovers objects from multi-view depth (`[1]`, `[2]`), checks rim/cavity grasps, and completes multi-step sequences safely | [fulcrum_libero_long_10of10_reel.mp4](videos/fulcrum_libero_long_10of10_reel.mp4) |
| Irregular and curved objects | Handles thin concentric plates, curved bananas, and rolling spheres cleanly with closed-loop alignment | [ycb_real_plate_stack_banana_orange_1x.mp4](videos/ycb_real_plate_stack_banana_orange_1x.mp4) |
| Open-world RGB-D benchmark | Discovers unknown objects from depth, pushes wide crates, pulls rotated drawers, pours liquid, and aligns wrist yaw for rotated picks | [fulcrum_panda_rgbd_benchmark.mp4](videos/fulcrum_panda_rgbd_benchmark.mp4) |
| Asynchronous execution | Overlaps VLM planning with 1 kHz arm execution (`submit`, `status`, `cancel`) and reconciles every step against live world state | - |
| Human disturbance recovery | Re-locks onto bumped, slid, rotated, or toppled objects using 3D shape and color signatures without waking the AI | - |
| Contact, jam, and slip sensing | Estimates external forces from joint motion (`observer.rs`) to detect touchdown, drawer end stops, and slipped grasps with no F/T sensor | - |
| Honest safety stops | Refuses impossible or unsafe actions before moving or brakes in 1 ms with exact typed faults (`BlockedBy`, `UnreachablePose`, `TrackingLost`, `GripperEmpty`, `UnstableStack`, `SweptCollision`, `Cancelled`) | - |

## How It Works

### 1. Asynchronous task handling ([jobs.rs](crates/fulcrum-mcp/src/jobs.rs))

Waiting synchronously on a VLM for every robot move slows long tasks down. Fulcrum lets the AI keep reasoning while the arm executes continuously:

- **Non-blocking job queue (`submit`, `status`, `cancel`):** `submit` accepts `{skill, args}` or multi-step `{steps: [...]}` plans and returns a `job_id` immediately. A background worker runs steps in order while `status` streams state (`queued`, `running`, `succeeded`, `failed`, `cancelled`), current step index, and receipts.
- **Per-step live world reconciliation:** Before every step (in both `submit` jobs and `execute_plan`), Fulcrum re-reads live world state from shared memory and skips any step whose postcondition already holds (for example, `pick` when already holding the object, or `carry` and `stack` when already on or inside the destination). A plan computed from an older observation never redoes or undoes completed progress.
- **Fast cancellation and stall protection:** `cancel` stops the motion in flight within one control tick using the kernel cancel flag and drops queued steps. `emergency_stop` bypasses the queue and cancels everything ahead of it. Atomic command IDs and SeqLock stall checks ensure clean recovery (`BusStalled`) if a daemon stops mid-command.

### 2. RSI: Pretraining, consolidation, and post-training

Fulcrum improves physical reliability in a three-stage cycle without fine-tuning model weights:

- **Stage 1 (Pretrained base):** Any frozen VLM connects over MCP (`fulcrum_mcp`) and drives verified base skills (`tag_object`, `pick`, `carry`, `stack`, `push`, `pull_articulated`, `pour`, `flip`, `press`, `insert`).
- **Stage 2 (Consolidation into memory and multi-step plans):** Multi-step workflows run through unified self-checking skills (`carry`, `execute_plan`, `submit`), while successful grasps and tuned forces consolidate per object class inside persistent `SkillCache` (`--skill-memory`, saved to `~/.fulcrum/skills.json` across daemon restarts).
- **Stage 3 (Trace-driven post-training):** The disturbance benchmark (`cargo test --release -p fulcrum-mujoco --test disturbance_matrix -- --nocapture`) moves objects while the AI is thinking and mid-skill, failing immediately on any silent error and ratcheting the passing score (`MIN_ADAPTED`). Persistent JSONL traces and `fulcrum_daemon --report` (or the `get_harness_report` MCP tool) rank failure clusters `(skill, fault, link, failing stage)` so weak spots are fixed, re-verified against regression tests, and ratcheted upward.

### 3. Smart memory layer (`crates/fulcrum-memory`)

`WorldMemory` runs continuously at 60 to 200 Hz over zero-copy POSIX shared memory (`crates/fulcrum-shm`) with zero HTTP, WebSocket, or UDP overhead:

- **Topple-invariant object tracking (`LiveDisturbanceTracker`):** Stores every tagged object's pose, size-sorted 3D shape fingerprint, and RGB appearance signature (`visual_sig`). Even if a human slides an object across the table or knocks an upright object onto its side, Rust re-acquires it automatically without calling the AI. Objects that vanish past `tracking_max_age_ns` transition cleanly to `TrackingLost`.
- **3D voxel map and blind-spot shadows (`SparseEsdf` and `VisibilityGrid`):** Tracks which 3D grid cubes belong to which object (allowing fingers to touch a target while avoiding neighbors) and marks occluded space behind obstacles or inside shelves as off-limits until a second camera sees inside and proves it clear.
- **Persistent skill priors (`SkillCache`):** Remembers per-class grip force, grasp mode, approach clearance, and slip/jam counts across restarts.
- **Event ring buffer (`EpisodicDeltaLog`):** Records physical state transitions and disturbance relocations so `observe_world` always knows what changed recently.

### 4. Whole-arm planning and 1 kHz safety shield (`crates/fulcrum-control`)

- **Check before torque:** Reachability and collision clearances are checked at grasp and hover targets before moving the arm (`carry.rs` and `pick.rs`).
- **Multi-link RRT-Connect and swept checks:** Plans joint-space paths around clutter for all robot links, wrist housing, fingers, and carried payload (`planner.rs`), checked continuously with C11 and ARM64 NEON SIMD kernels (`crates/fulcrum-simd` and `swept.rs`) so thin obstacles cannot tunnel between steps.
- **1,000 Hz controller and brake shield:** Every millisecond, `fabric.rs` drives torques smoothly toward the target while steering the elbow away from obstacles, `shield.rs` verifies the arm can still brake to a full stop collision-free before accepting each tick, and `observer.rs` detects touchdown, end stops, jams, and slip from joint motion and torque alone.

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
- `--report` print ranked failure clusters from `--trace-log` and exit

### 3. Connect an MCP client

Print or install the MCP config for `claude`, `antigravity`, or `cursor`:

```bash
python3 scripts/install_mcp.py --client claude
python3 scripts/install_mcp.py --client antigravity --write
```
