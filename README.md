# Fulcrum

Fulcrum lets an AI model or coding agent (Claude Code, Antigravity, Cursor, Gemini, or GPT) control a robot arm through simple MCP tools, while a fast Rust and C engine runs 3D vision, collision checking, memory, and 1,000 Hz motor control locally.

The AI decides what needs to happen (for example, "pick up the mug and put it on the plate"). Fulcrum handles how to move the arm without hitting clutter, dropping the object, or guessing.

## How It Works

### 1. How the AI talks to the robot (MCP and shared memory)

The AI never controls robot motors or joint angles directly. It connects over standard MCP tools in [agent/mcp_server.py](agent/mcp_server.py), [agent/bimanual_mcp.py](agent/bimanual_mcp.py), and [agent/libero_mcp.py](agent/libero_mcp.py):

- `capture_view` and `observe_world` show live camera images and 3D scene state.
- `tag_object` lets the AI name an unknown cluster (`[1]`, `[2]`, ...) as `mug`, `plate`, or `drawer`.
- Skill tools (`pick`, `place`, `carry`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, `bimanual_parallel`, `bimanual_handoff`, `bimanual_coupled_carry`) tell the robot what action to perform.
- `get_trace` and `emergency_stop` inspect execution logs or stop the arm immediately.

Instead of slow HTTP or WebSocket calls between processes, commands and sensor state pass through zero-copy POSIX shared memory (`crates/fulcrum-shm`) with lock-free ring buffers and SeqLocks.

### 2. How the robot sees and remembers (`crates/fulcrum-memory`)

Camera depth frames are turned into clean 3D object clusters with C11 and ARM64 NEON kernels (`crates/fulcrum-simd`) without peeking at simulator ground-truth names. `WorldMemory` maintains four kinds of live working memory while a task runs:

- **Object memory (`ObjectRegistry` and `LiveDisturbanceTracker`):** Stores every tagged object's pose, size, visibility (`Visible`, `Occluded`, `HeldByGripper`, `TrackingLost`), and an 8-number shape-and-color fingerprint. If a human bumps, slides, or knocks an object over mid-task, the tracker finds it again automatically without waking the AI. If an object vanishes past its timeout, it marks `TrackingLost` and refuses to grab empty air.
- **3D space and shadow memory (`SparseEsdf` and `VisibilityGrid`):** Tracks which 3D grid voxels belong to which object and where the table surface is. Hidden areas behind boxes or inside shelves are kept off-limits until another camera (such as the wrist camera) sees inside and proves that space is empty.
- **Grip memory (`SkillCache`):** Remembers per object class what grip force worked, preferred grasp style, and past successes, slips, or jams.
- **Recent event log (`EpisodicDeltaLog`):** Records physical changes (disturbances, slips, task completion) so `observe_world` reports what changed since the last check.

### 3. How the robot plans and moves safely (`crates/fulcrum-control`)

Every command passes through `ManipulationKernel`, which checks safety before and during motion:

- **Check before moving:** Skills like `carry` check reachability and clearance at both the grasp and drop poses before sending motor torques. If a pose cannot be reached (`UnreachablePose`) or another object blocks the path (`BlockedBy`), the skill stops cleanly with a fault instead of crashing into the scene.
- **Orientation and grasp selection:** `pick` rotates the gripper to fit the object's live orientation, switches to rim grasps or wide scoops for bowls and plates, or uses thin-pinch grasps for flat tools.
- **Whole-arm path planning (`planner.rs`):** Multi-start inverse kinematics and bidirectional RRT-Connect plan paths for every arm link, the wrist housing, the fingers, and whatever payload is being carried.
- **Continuous collision checking (`swept.rs`):** Checks swept capsules along motion segments so thin obstacles cannot slip between time steps.
- **1,000 Hz torque controller and brake shield (`fabric.rs` and `shield.rs`):** Every millisecond, the controller computes smooth joint torques while pushing the elbow away from obstacles. Before applying any torque tick, the safety shield checks if the arm can still brake to a full stop without hitting anything; if not, it applies braking immediately.
- **Sense of touch without an F/T sensor (`observer.rs`):** A generalized-momentum observer estimates external forces from joint motion and motor torques so the arm can feel table touchdown, drawer end stops, jams, and object slip.

### 4. Skills and two-arm manipulation

All physical skills run closed-loop inside `crates/fulcrum-control/src/skills/`:

- **Single-arm skills:** `pick`, `place`, `carry` (verifies the object actually landed stably after release), `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, and optional blocker clearing (`rearrange.rs`).
- **Two-arm bottle opening (`unscrew.rs` and `agent/platforms/two_arm_grasp.py`):** One arm holds the bottle steady with enough preload to keep it from spinning while the second arm pinches the cap, twists in wrist-joint cycles, ratchets back cleanly within joint limits, and lifts the cap once the threads run out.

### 5. Simulators and backends (`crates/fulcrum-mujoco` and `agent/`)

`fulcrum_daemon` wraps MuJoCo directly in C and Rust (`crates/fulcrum-mujoco`), supporting the 7-DoF Franka Panda, 6-DoF UR6, and capsule arms across built-in scenes (`benchmark`, `arena`, `stack`, `flip`, `blocker`).

Python adapters under `agent/` wrap external simulation suites and datasets for testing and recording: LIBERO (`libero_adapter.py`), scanned YCB objects (`ycb_real_adapter.py`), bottle unscrewing (`ycb_bottle.py`), RoboCasa (`robocasa_adapter.py`), cloth folding (`cloth_real`), and real RGB-D object detection (`real_rgbd_eval.py`).

## Demos

Recorded runs and evaluation artifacts in `videos/`:

- **LIBERO-Long (`libero_10`, all 10 tasks):** Full 10-task reel in [videos/fulcrum_libero_long_10of10_reel.mp4](videos/fulcrum_libero_long_10of10_reel.mp4), plus individual Claude MCP runs in [videos/claude_libero10_task0.mp4](videos/claude_libero10_task0.mp4) through [videos/claude_libero10_task9.mp4](videos/claude_libero10_task9.mp4), fast real-time pick-and-place in [videos/libero_10_task_0_fast_1x.mp4](videos/libero_10_task_0_fast_1x.mp4), and rim-grasp bowl placement in [videos/libero_10_task_3_rim_async_1x.mp4](videos/libero_10_task_3_rim_async_1x.mp4).
- **Pure RGB-D tabletop benchmark (`fulcrum_daemon`):** Open-world depth cluster discovery, tagging, push, drawer pull, pour, and rotated pick in [videos/fulcrum_panda_rgbd_benchmark.mp4](videos/fulcrum_panda_rgbd_benchmark.mp4).
- **Scanned YCB objects (`plate`, `banana`, `orange`):** Concentric ceramic plate stacking, curved banana waist grasping, and zero-drop orange placement in [videos/ycb_real_plate_stack_banana_orange_1x.mp4](videos/ycb_real_plate_stack_banana_orange_1x.mp4) and pivot plate stacking in [videos/pivot_plate_stack_s1_70.mp4](videos/pivot_plate_stack_s1_70.mp4).
- **Two-arm bottle opening:** Dual-arm cap unscrewing and set-down in [videos/open_bottle/two_arm_success.mp4](videos/open_bottle/two_arm_success.mp4) and autonomous VLM run in [videos/open_bottle/two_arm_vlm_sonnet.mp4](videos/open_bottle/two_arm_vlm_sonnet.mp4).
- **Thin tool pinching:** Thin knife and screwdriver picks in [videos/thin_pinch/knife_thin_pinch.mp4](videos/thin_pinch/knife_thin_pinch.mp4) and [videos/thin_pinch/screwdriver_pick.mp4](videos/thin_pinch/screwdriver_pick.mp4).
- **Cloth folding:** Skirt folding simulation in [videos/fold_skirt_seed0.mp4](videos/fold_skirt_seed0.mp4) and real garment folding metrics in [videos/cloth_real/summary.json](videos/cloth_real/summary.json).
- **LIBERO-90 sample runs & real RGB-D detection:** Mixed task clips in [videos/libero90_mcp_17/all.mp4](videos/libero90_mcp_17/all.mp4) (results in [videos/libero90_mcp_17/results.csv](videos/libero90_mcp_17/results.csv)) and HOPE/YCB-V depth detection summaries in [videos/real_rgbd/hope_summary.json](videos/real_rgbd/hope_summary.json) and [videos/real_rgbd/ycbv_summary.json](videos/real_rgbd/ycbv_summary.json).

## Getting Started

### 1. Build and test the Rust engine

```bash
cargo build --release
cargo test --release --workspace -- --test-threads=4
```

### 2. Run the Python test suite

```bash
PYTHONPATH=.:third_party/LIBERO .venv/bin/python -m pytest agent/tests -v
```

### 3. Start the 1 kHz robot daemon

```bash
./target/release/fulcrum_daemon \
  --robot panda \
  --scene benchmark \
  --realtime-scale 0.5 \
  --shm-path /tmp/fulcrum_bus.shm \
  --export-xml /tmp/fulcrum_scene.xml
```

Useful flags:
- `--robot panda | ur6 | capsule`
- `--scene benchmark | arena | stack | flip | blocker`
- `--perception rgbd | oracle` (`rgbd` uses calibrated depth raycasting with no ground-truth peeking)
- `--start-untagged` and `--randomize-seed <N>`

To watch the simulation live at 60 FPS on macOS:

```bash
PYTHONPATH=. .venv/bin/mjpython -m agent.live_viewer \
  --shm-path /tmp/fulcrum_bus.shm --xml-path /tmp/fulcrum_scene.xml
```

### 4. Connect an MCP client

Print the MCP server entry for Claude Code, Antigravity, or Cursor:

```bash
python3 scripts/install_mcp.py --client claude
```

Or write it straight into your client config:

```bash
python3 scripts/install_mcp.py --client antigravity --write
```

### 5. Run the LIBERO benchmark

```bash
PYTHONPATH=.:third_party/LIBERO .venv/bin/python -m agent.benchmark_runner \
  --suite libero_10 \
  --tasks 0,1,4,5 \
  --init-states 1,2,3 \
  --modes async \
  --workers 2 \
  --via-mcp \
  --backend claude-cli \
  --out-dir benchmarks
```
