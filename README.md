# Fulcrum

Fulcrum lets any vision-language model or coding agent (Claude Code, Antigravity, Cursor, Gemini, or GPT) control a robot arm through simple MCP tools, while a fast Rust and C engine runs 3D vision, memory, collision checking, and 1,000 Hz motor control locally.

The AI decides what needs to happen (for example, "unscrew the bottle cap" or "put the mug in the basket"). Fulcrum handles how to move safely without crashing, dropping objects, or guessing.

## Live Demos

Two-arm bottle opening (left arm holds the bottle steady against spin while the right arm ratchets the cap and sets it down clear):

<video src="videos/open_bottle/two_arm_success.mp4" controls autoplay loop muted playsinline width="100%"></video>

LIBERO-Long 10-task benchmark reel with pure RGB-D perception:

<video src="videos/fulcrum_libero_long_10of10_reel.mp4" controls autoplay loop muted playsinline width="100%"></video>

Scanned YCB objects (concentric ceramic plate stacking, curved banana waist grasp, zero-drop rolling orange) and cloth folding:

<video src="videos/ycb_real_plate_stack_banana_orange_1x.mp4" controls autoplay loop muted playsinline width="100%"></video>

<video src="videos/fold_skirt_seed0.mp4" controls autoplay loop muted playsinline width="100%"></video>

## Tasks and Demos

| Task | How Fulcrum handles it | Demo |
| --- | --- | --- |
| Two-arm bottle opening | Holds bottle with preload, unscrews cap in wrist cycles, sets cap down | [two_arm_success.mp4](videos/open_bottle/two_arm_success.mp4), [two_arm_vlm_sonnet.mp4](videos/open_bottle/two_arm_vlm_sonnet.mp4) |
| LIBERO-Long (`libero_10`) | Multi-view RGB-D clustering, rim grasps, swept wrist collision guard | [fulcrum_libero_long_10of10_reel.mp4](videos/fulcrum_libero_long_10of10_reel.mp4), [claude_libero10_task0.mp4](videos/claude_libero10_task0.mp4), [libero_10_task_3_rim_async_1x.mp4](videos/libero_10_task_3_rim_async_1x.mp4) |
| Scanned YCB manipulation | Concentric plate nesting, banana medial-spine grasp, rolling orange carry | [ycb_real_plate_stack_banana_orange_1x.mp4](videos/ycb_real_plate_stack_banana_orange_1x.mp4), [pivot_plate_stack_s1_70.mp4](videos/pivot_plate_stack_s1_70.mp4) |
| Open-world tabletop benchmark | Discovers unknown objects from depth, push, drawer pull, pour, rotated pick | [fulcrum_panda_rgbd_benchmark.mp4](videos/fulcrum_panda_rgbd_benchmark.mp4) |
| Thin tools and cloth folding | Thin-pinch grasp for flat knives/screwdrivers and garment fold execution | [knife_thin_pinch.mp4](videos/thin_pinch/knife_thin_pinch.mp4), [screwdriver_pick.mp4](videos/thin_pinch/screwdriver_pick.mp4), [fold_skirt_seed0.mp4](videos/fold_skirt_seed0.mp4), [cloth_real summary](videos/cloth_real/summary.json) |
| LIBERO-90 and real RGB-D sets | Sample LIBERO-90 MCP episodes and HOPE/YCB-V depth clustering runs | [all.mp4](videos/libero90_mcp_17/all.mp4), [results.csv](videos/libero90_mcp_17/results.csv), [hope_summary.json](videos/real_rgbd/hope_summary.json), [ycbv_summary.json](videos/real_rgbd/ycbv_summary.json) |

## How It Works

### 1. MCP control over shared memory

The AI talks to Fulcrum through standard MCP tools in [agent/mcp_server.py](agent/mcp_server.py), [agent/bimanual_mcp.py](agent/bimanual_mcp.py), and [agent/libero_mcp.py](agent/libero_mcp.py):

- `capture_view` and `observe_world` return camera frames with numbered `[1]`, `[2]` badges and 3D scene relations (`soup INSIDE basket`).
- `tag_object` binds a name (`mug`, `plate`, `drawer`) to a live 3D cluster.
- Skill tools (`pick`, `place`, `carry`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`, `bimanual_parallel`, `bimanual_handoff`, `bimanual_coupled_carry`) execute physical actions.
- `get_trace` and `emergency_stop` inspect per-millisecond execution traces or stop the arm immediately.

Robot state and commands flow between processes through zero-copy POSIX shared memory (`crates/fulcrum-shm`) instead of HTTP or WebSockets.

### 2. How the smart memory layer works

Fulcrum splits memory into fast real-time working memory in Rust (`crates/fulcrum-memory`) and compact cross-step permanence in Python ([agent/episodic_memory.py](agent/episodic_memory.py)):

- **Shape and color re-identification (`LiveDisturbanceTracker`):** Every object keeps a size-sorted 3D shape plus brightness-free chroma fingerprint. If a human pushes, rotates, or knocks an object onto its side while the robot is working, Rust re-locks onto it automatically without calling the AI again, using tolerances derived from camera depth-sample spacing rather than magic thresholds. If an object disappears past its timeout, it marks `TrackingLost` and refuses to grab empty air.
- **3D voxel map and shadow memory (`SparseEsdf` and `VisibilityGrid`):** Tracks which 3D grid cubes belong to which object (so the gripper can touch a target while avoiding everything else) and keeps unseen shadows behind obstacles off-limits until another camera sees inside.
- **Grip memory (`SkillCache`):** Stores per-class grip force, grasp offset, and slip/jam counts so the arm learns how hard to squeeze.
- **Closed-container permanence (`EpisodicMemoryGraph`):** When an object is placed inside a drawer or container and the door shuts, it disappears from live cameras. Instead of forgetting it or feeding huge video history back into the VLM, Fulcrum keeps a compact `STORED_INSIDE` record (`initial_pos`, `pickup_count`, and containment history) in roughly 80 prompt tokens and promotes the object back to `VISIBLE` as soon as the container opens.

### 3. How asynchronous planning works ([agent/async_orchestrator.py](agent/async_orchestrator.py))

Calling a VLM takes seconds, while the robot runs at 1,000 Hz. Stopping after every single move wastes time and tokens, so Fulcrum overlaps thinking and moving safely:

1. **Think while moving:** While the arm executes the current queued steps, the VLM prepares the next plan revision in the background from a snapshot.
2. **Reconcile delayed replies (`reconcile_delayed_plan`):** When a background VLM response returns late, any ops that already finished since that snapshot are stripped out, and a stale leading `pick` is dropped if the gripper is already holding the object.
3. **World-state plan stamps ([agent/plan_versioning.py](agent/plan_versioning.py)):** Every plan op is stamped with the pose, held flag, and container of the objects it uses. Before starting each op, Fulcrum compares the stamp against the live world; if a referenced object drifted or changed state, the stale remainder is discarded and a replan runs.
4. **Instant fault flush:** If a 1 kHz safety fault fires during execution, all remaining queued commands are flushed immediately and the planner wakes up right away with the exact fault report.

### 4. How RSI (Recursive Self-Improvement) works (`agent/rsi/`)

Fulcrum improves task reliability without training or fine-tuning any model weights:

1. **Trace microbenchmarking ([agent/rsi/microbench.py](agent/rsi/microbench.py)):** Runs skills across randomized seeds and inspects Rust shared-memory traces (`CommandTrace`) to find the exact failing stage, colliding link, peak force, and clearance margin.
2. **AST safety sandbox ([agent/rsi/code_rsi.py](agent/rsi/code_rsi.py)):** When proposing new composite Python skills, an AST validator statically rejects imports, file/network calls, unbounded `while` loops, or any code that bypasses `adapter.execute_skill` or safety checks.
3. **Statistical gate ([agent/rsi/acceptance.py](agent/rsi/acceptance.py) and [agent/rsi/loop.py](agent/rsi/loop.py)):** A new prompt strategy or composite skill is kept only if its held-out Wilson lower confidence bound beats the current best rate and all regression cases still pass (ties broken by lower execution cost).

### 5. Safety, skills, and two-arm manipulation (`crates/fulcrum-control`)

- **Pre-checks before torque:** Skills check reachability (`UnreachablePose`) and blockers (`BlockedBy`) before driving the motors, and can park blockers aside when authorized.
- **Whole-arm planning and continuous collision checks:** Bidirectional RRT-Connect plans paths for every robot link, fingers, and held payload, with conservative swept-volume checking (`swept.rs`) so thin obstacles cannot tunnel between steps.
- **1,000 Hz brake shield and touch observer:** Every millisecond, `fabric.rs` drives joint torques toward the goal while `shield.rs` checks that the arm can still brake to a stop without collision. `observer.rs` estimates external forces from joint motion to detect touchdown, drawer stops, jams, and slip with no F/T sensor.
- **Two-arm bottle opening (`unscrew.rs`):** One arm braces the bottle with enough preload to keep it from twisting while the second arm pinches the cap, turns in wrist-joint ratchet cycles, and lifts the cap free.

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

Flags: `--robot panda | ur6 | capsule`, `--scene benchmark | arena | stack | flip | blocker`, `--perception rgbd | oracle`, `--start-untagged`, `--randomize-seed <N>`.

Watch live at 60 FPS on macOS:

```bash
PYTHONPATH=. .venv/bin/mjpython -m agent.live_viewer \
  --shm-path /tmp/fulcrum_bus.shm --xml-path /tmp/fulcrum_scene.xml
```

### 4. Connect an MCP client

Print or install the MCP config for `claude`, `antigravity`, or `cursor`:

```bash
python3 scripts/install_mcp.py --client claude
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
