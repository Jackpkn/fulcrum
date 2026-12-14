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
| Long-horizon tabletop tasks | Discovers objects from multi-view depth, checks rim and cavity grasps, and completes multi-step sequences safely | [fulcrum_libero_long_10of10_reel.mp4](videos/fulcrum_libero_long_10of10_reel.mp4) |
| Irregular and curved objects | Handles thin concentric plates, curved bananas, and rolling spheres cleanly with closed-loop alignment | [ycb_real_plate_stack_banana_orange_1x.mp4](videos/ycb_real_plate_stack_banana_orange_1x.mp4) |
| Open-world RGB-D benchmark | Discovers unknown objects from depth, pushes wide crates, pulls rotated drawers, pours liquid, and aligns wrist yaw for rotated picks | [fulcrum_panda_rgbd_benchmark.mp4](videos/fulcrum_panda_rgbd_benchmark.mp4) |
| Asynchronous reasoning and control | Runs slow VLM planning, 60-200 Hz world tracking, and 1,000 Hz motor control in parallel (`submit`, `status`, `cancel`) and reconciles delayed plans against live progress | - |
| Human disturbance recovery | Re-locks onto bumped, slid, rotated, or toppled objects using 3D shape and color signatures without waking the AI | - |
| Contact, jam, and slip sensing | Estimates external forces from joint motion (`observer.rs`) to detect touchdown, drawer end stops, and slipped grasps with no F/T sensor | - |
| Honest safety stops | Refuses impossible or unsafe actions before moving or brakes in 1 ms with exact typed faults (`BlockedBy`, `UnreachablePose`, `TrackingLost`, `GripperEmpty`, `UnstableStack`, `SweptCollision`, `Cancelled`) | - |

## How It Works

### 1. RSI: Pretraining, consolidation, and post-training (frozen model weights)

Most robot systems try to improve by retraining neural network weights on massive datasets. Fulcrum keeps the vision-language model frozen and runs Recursive Self-Improvement (RSI) on the **harness** around the model: its task strategy, verified native skills, and persistent physical memory, following a three-stage cycle:

- **Stage 1: Pretraining shared capabilities across tasks.** Instead of inventing one-off fixes per scene, Fulcrum builds a single shared strategy and reusable set of core skills (`observe_world`, `capture_view`, `tag_object`, `pick`, `place`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`). Execution traces are compared across runs to extract general lessons (better pre-grasp offsets, visibility rules, collision checks), validated against targeted and regression suites before anything is kept.
- **Stage 2: Consolidation into self-checking native tools.** Writing multi-step scripts (`locate`, `reach check`, `pick`, `place`, `verify`) on every VLM turn is slow and token-heavy. Consolidation packages recurring sequences into unified native MCP tools like `carry(object, destination)` ([carry.rs](crates/fulcrum-control/src/skills/carry.rs)). A single `carry` call locates the object and target in live 3D memory, runs a collision-free inverse-kinematics dry run at both grasp and hover poses before applying any torque (refusing cleanly if unreachable or blocked), executes live-tracked pick and place, measures the 3D placement error, and performs one bounded local re-pick or re-place if it misses. Instead of burning tokens re-coding low-level control every step, the AI sends one compact call and receives one compact outcome (`ok`, measurements, or the exact failing stage). At the same time, proven grip forces, grasp modes, and clearances consolidate per object class into persistent `SkillCache` (`--skill-memory`, saved to `~/.fulcrum/skills.json`).
- **Stage 3: Post-training for target tasks.** When adapting to a new task or setup, the frozen VLM and the consolidated native skill library stay intact while the task strategy adapts on top of them. Running the disturbance suite (`cargo test --release -p fulcrum-mujoco --test disturbance_matrix -- --nocapture`) shifts, slides, and blocks objects while the AI is thinking and mid-skill, failing immediately on any silent error and ratcheting up the required passing score (`MIN_ADAPTED`). Persistent JSONL traces and `fulcrum_daemon --report` (or the `get_harness_report` MCP tool) rank failure clusters `(skill, fault, link, failing stage)` so weak spots in the strategy or edge handling are repaired, checked against regressions, and locked in.

### 2. Asynchronous reasoning and control ([jobs.rs](crates/fulcrum-mcp/src/jobs.rs))

In a blocking loop, the robot freezes every time the AI stops to look at an image and think, and by the time a plan comes back, objects may have shifted or earlier motions may have changed the scene. Fulcrum decouples slow reasoning from fast physical reaction across three independent rates communicating through timestamped shared state:

- **Three decoupled rates:** The **1,000 Hz control and safety shield** holds smooth torques, tracks moving targets, and brakes within 1 ms on faults; **60-200 Hz 3D world memory** keeps tracking object poses and voxels over zero-copy shared memory; and the **0.1-2 Hz VLM planner** reasons asynchronously over fresh camera views and world state without ever pausing the arm between thoughts.
- **Non-blocking jobs (`submit`, `status`, `cancel`):** `submit` accepts a single skill or a multi-step `{steps: [...]}` plan and returns a `job_id` immediately so the AI can continue reasoning or inspecting the scene while the robot executes. `status` reports live progress (`queued`, `running`, `succeeded`, `failed`, `cancelled`), active step index, and execution receipts.
- **Reconciling delayed plans with live progress:** Because real physical time passes while a model computes a plan, Fulcrum reconciles every queued step right before execution in `run_plan` (for both async `submit` jobs and `execute_plan`). It re-reads the live world from shared memory and skips any step whose postcondition already holds (for example, skipping `pick` if the gripper is already holding that object, or skipping `carry` and `stack` when the object is already seated at the destination). A plan generated from an older observation never undoes completed progress or repeats finished work.
- **One-tick cancellation and fault stops:** `cancel` triggers the kernel's atomic cancel flag to stop motion in flight within a single control tick and drops remaining queued steps. `emergency_stop` bypasses the queue immediately, and atomic command IDs plus SeqLock health checks catch stalled daemons cleanly (`BusStalled`).

### 3. Smart memory layer (`crates/fulcrum-memory`)

`WorldMemory` runs continuously over zero-copy POSIX shared memory (`crates/fulcrum-shm`) with no HTTP, WebSocket, or UDP latency:

- **Topple-invariant object tracking (`LiveDisturbanceTracker`):** Stores every tagged object's pose, size-sorted 3D shape fingerprint, and RGB appearance signature (`visual_sig`). Even if a human slides an object across the table or knocks an upright bottle onto its side while the AI is thinking, Rust re-acquires it automatically without waking the AI. Objects absent longer than `tracking_max_age_ns` transition cleanly to `TrackingLost`.
- **3D voxel map and blind-spot shadows (`SparseEsdf` and `VisibilityGrid`):** Tracks which 3D grid cubes belong to which object (allowing fingers to touch a target while avoiding neighbors) and marks occluded space behind obstacles or inside shelves as off-limits until a second camera sees inside and proves it clear.
- **Persistent skill priors (`SkillCache`):** Remembers per-class grip force, grasp mode, approach clearance, and slip or jam counts across daemon restarts.
- **Event ring buffer (`EpisodicDeltaLog`):** Records physical state transitions and disturbance relocations so `observe_world` always reports what changed while the AI was away.

### 4. Whole-arm planning and 1 kHz safety shield (`crates/fulcrum-control`)

- **Check before torque:** Reachability and collision clearances are verified at grasp and hover targets before moving the arm (`carry.rs` and `pick.rs`).
- **Multi-link RRT-Connect and swept checks:** Plans joint-space paths around clutter for all robot links, wrist housing, fingers, and carried payload (`planner.rs`), checked continuously with C11 and ARM64 NEON SIMD kernels (`crates/fulcrum-simd` and `swept.rs`) so thin obstacles cannot tunnel between steps.
- **1,000 Hz controller and brake shield:** Every millisecond, `fabric.rs` drives torques smoothly toward the target while steering the elbow away from obstacles, `shield.rs` verifies the arm can still brake to a full stop collision-free before accepting each tick, and `observer.rs` detects touchdown, drawer end stops, jams, and slip from joint motion and torque alone.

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
