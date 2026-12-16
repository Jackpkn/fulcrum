# Fulcrum

[Accepted architecture](docs/architecture/fulcrum.md) · [Current experiment](docs/architecture/current.md) · [Validation results](docs/validation/control.md)

Fulcrum lets any pretrained vision-language model or coding agent (Claude Code, Antigravity, Cursor, Gemini, or GPT) run robot manipulation tasks without training model weights, while a fast Rust and C engine handles 3D vision, memory, collision checking, and 1,000 Hz motor control locally.

The AI decides what needs to happen. Fulcrum handles how to move safely, track changes, recover from disturbances, and verify results.

## Live Demos

Two-arm bottle opening (left arm holds the bottle steady against spin while the right arm ratchets the cap in wrist cycles and sets it down clear):

<video src="videos/open_bottle/two_arm_success.mp4" controls autoplay loop muted playsinline width="100%"></video>

LIBERO-Long 10-task benchmark reel with pure RGB-D perception:

<video src="videos/fulcrum_libero_long_10of10_reel.mp4" controls autoplay loop muted playsinline width="100%"></video>

Scanned YCB objects (concentric ceramic plate stacking, curved banana waist grasp, zero-drop rolling orange) and cloth folding:

<video src="videos/ycb_real_plate_stack_banana_orange_1x.mp4" controls autoplay loop muted playsinline width="100%"></video>

<video src="videos/fold_skirt_seed0.mp4" controls autoplay loop muted playsinline width="100%"></video>

## Tasks and Demos

| Task | How Fulcrum handles it | Demo |
| --- | --- | --- |
| Two-arm bottle opening | Left arm holds bottle with preload; right arm unscrews cap and sets it clear | [two_arm_success.mp4](videos/open_bottle/two_arm_success.mp4), [two_arm_vlm_sonnet.mp4](videos/open_bottle/two_arm_vlm_sonnet.mp4) |
| LIBERO-Long (`libero_10`) | Multi-view RGB-D clustering, rim grasps, swept wrist collision guard | [fulcrum_libero_long_10of10_reel.mp4](videos/fulcrum_libero_long_10of10_reel.mp4), [claude_libero10_task0.mp4](videos/claude_libero10_task0.mp4), [libero_10_task_3_rim_async_1x.mp4](videos/libero_10_task_3_rim_async_1x.mp4) |
| Scanned YCB manipulation | Concentric plate nesting, banana medial-spine grasp, rolling orange carry | [ycb_real_plate_stack_banana_orange_1x.mp4](videos/ycb_real_plate_stack_banana_orange_1x.mp4), [pivot_plate_stack_s1_70.mp4](videos/pivot_plate_stack_s1_70.mp4) |
| Open-world tabletop benchmark | Discovers unknown objects from depth, push, drawer pull, pour, rotated pick | [fulcrum_panda_rgbd_benchmark.mp4](videos/fulcrum_panda_rgbd_benchmark.mp4) |
| Thin tools and cloth folding | Thin-pinch grasp for flat knives/screwdrivers and garment fold execution | [knife_thin_pinch.mp4](videos/thin_pinch/knife_thin_pinch.mp4), [screwdriver_pick.mp4](videos/thin_pinch/screwdriver_pick.mp4), [fold_skirt_seed0.mp4](videos/fold_skirt_seed0.mp4), [cloth_real summary](videos/cloth_real/summary.json) |
| LIBERO-90 and real RGB-D sets | Sample LIBERO-90 MCP episodes and HOPE/YCB-V depth clustering runs | [all.mp4](videos/libero90_mcp_17/all.mp4), [results.csv](videos/libero90_mcp_17/results.csv), [hope_summary.json](videos/real_rgbd/hope_summary.json), [ycbv_summary.json](videos/real_rgbd/ycbv_summary.json) |

## How It Works

### 1. How asynchronous task handling works ([agent/async_orchestrator.py](agent/async_orchestrator.py))

Calling a VLM takes several seconds while the robot runs at 1,000 Hz. Stopping after every single step wastes both time and tokens, while blindly queuing future moves fails if the world shifts. Fulcrum handles this with an event-driven loop:

- **Overlap thinking and moving:** Turn 0 runs synchronously so initial object tags and the first skill queue exist. After that, the main thread runs queued skills continuously while a background planner thread calls the VLM on a fresh snapshot to prepare upcoming steps.
- **Reconcile late VLM replies (`reconcile_delayed_plan`):** When a background VLM reply arrives seconds later, Fulcrum drops ops already finished since that snapshot, skips the currently running op (only preempting it once if it has run for at least 3.0s), and removes incompatible head ops such as a `pick` or `carry` while the gripper already holds something, or a bare `place` when the gripper is empty.
- **World-state plan stamps ([agent/plan_versioning.py](agent/plan_versioning.py)):** Every plan is stamped with the pose, held state, and container of every object it references. Changes made by the robot's own completed actions are folded back into the stamp (`rebaselined`). Before running each op, if a referenced object drifted beyond `pose_tolerance_m`, changed container, or lost tracking, the stale rest of the plan is thrown away (`STALE_PLAN`) and a replan starts.
- **Goal ledger checks (`evaluate_goal_ledger`):** Tracks requested goal relations and keeps accumulating them so late replies cannot shrink the goal. It blocks premature `done` responses while goal relations remain unmet, prevents moving an object whose goal is already verified, and refuses relabeling finished objects unless their step faulted.
- **Instant fault interrupt:** If a 1 kHz safety fault fires during execution, pending queued ops are flushed immediately and the planner wakes up right away with the fault context.

### 2. How RSI works: pretraining, consolidation, and post-training (`agent/rsi/`)

Instead of collecting huge datasets or fine-tuning neural network weights, Fulcrum mirrors a three-stage improvement cycle over frozen pretrained models:

- **Stage 1 (Pretrained base):** Start with any frozen VLM and base primitives (`tag_object`, `pick`, `place`, `carry`, `stack`). Unconsolidated `v0` behavior takes extra VLM turns and is fragile when object cluster IDs or clutter change across random seeds.
- **Stage 2 (Consolidation):** Repeated multi-step patterns are consolidated into single verified, self-checking composite tools (`CompositeSkillRegistry` in [agent/rsi/code_rsi.py](agent/rsi/code_rsi.py)) and per-class force/grasp priors (`SkillCache` in `crates/fulcrum-memory`). For example, [agent/rsi/ycb_microbench.py](agent/rsi/ycb_microbench.py) consolidates raw multi-call YCB packing (`v0`) into one affordance-grounded skill (`v1`) that binds thin plates, curved banana spines, and rolling spheres cleanly before stacking and carrying.
- **Stage 3 (Trace-driven post-training):** [agent/rsi/microbench.py](agent/rsi/microbench.py) runs skills across randomized seeds and reads Rust shared-memory execution traces (`CommandTrace`: failing stage, colliding link, peak force, 1 kHz jitter). Candidate prompt rules ([agent/rsi/loop.py](agent/rsi/loop.py)) and AST-sandboxed composite code (`validate_skill_code_ast`, which blocks imports, OS/network calls, unbounded loops, and safety bypasses) are generated from those failure traces.
- **Strict statistical retention ([agent/rsi/acceptance.py](agent/rsi/acceptance.py)):** A new candidate replaces the incumbent only if it breaks zero regression cases and either its held-out Wilson lower confidence bound beats the incumbent rate (`cand_low >= inc_rate` with `cand_rate > inc_rate`) or it matches accuracy (`cand_low >= inc_low`) with strictly lower execution cost.

### 3. How the smart memory layer works

Memory is split into fast physical memory in Rust (`crates/fulcrum-memory`) and compact long-horizon memory in Python ([agent/episodic_memory.py](agent/episodic_memory.py)):

- **Shape and color disturbance tracking (`LiveDisturbanceTracker`):** Every tagged object keeps a size-sorted 3D shape plus brightness-free color-spread signature (`sort3_extents_desc` and `perception.rs`). If a human pushes, rotates, or knocks an object onto its side, Rust re-locks onto it automatically without calling the VLM again. Tolerances come directly from camera depth-sample spacing (`range / focal_length`), tracked extents, and gripper geometry rather than magic constants. If an object truly disappears past `tracking_max_age_ns`, it transitions to `TrackingLost` so the arm never grabs thin air.
- **3D voxel obstacle and shadow memory (`SparseEsdf` and `VisibilityGrid`):** Tracks which 3D grid cubes belong to which object (so fingers can touch a target while avoiding neighbors) and treats occluded space behind clutter or inside shelves as off-limits until another camera looks inside and carves it free. Even when a tagged object is temporarily blocked from view (`Occluded`), its last known box stays stamped in the voxel map so the arm does not collide with hidden objects.
- **Grip and event memory (`SkillCache` and `EpisodicDeltaLog`):** Stores working grip forces, grasp offsets, and slip/jam counts per object class, plus a ring buffer of physical events sent to shared memory.
- **Closed-container permanence (`EpisodicMemoryGraph`):** When an object is placed `INSIDE` a drawer or container and the door closes, depth cameras stop seeing it. Instead of losing the object or feeding long image history to the VLM, Fulcrum keeps a `STORED_INSIDE` record (`initial_pos`, `initial_container`, `pickup_count`, and transition ledger) in roughly 80 prompt tokens, promotes it back to `VISIBLE` when reopened, and can infer sorting rules from before/after demos.

### 4. MCP communication, 1 kHz safety, and two-arm skills

- **MCP over shared memory ([agent/mcp_server.py](agent/mcp_server.py), [agent/bimanual_mcp.py](agent/bimanual_mcp.py), [agent/libero_mcp.py](agent/libero_mcp.py)):** Exposes `capture_view`, `observe_world`, `tag_object`, single-arm skills, dual-arm bimanual skills, `get_trace`, and `emergency_stop`. Processes talk through lock-free POSIX shared memory (`crates/fulcrum-shm`).
- **Whole-arm planning and 1 kHz shield (`crates/fulcrum-control`):** Checks reachability and blockers before moving (`UnreachablePose`, `BlockedBy`, optional auto-clear), plans collision-free paths across all arm links and held payloads (`planner.rs` and `swept.rs`), runs operational-space torque control (`fabric.rs`), checks every millisecond that the arm can still brake to a stop safely (`shield.rs`), and estimates external forces from joint motion (`observer.rs`) to feel contact, drawer end stops, and slip.
- **Two-arm bottle opening (`unscrew.rs` and [agent/platforms/two_arm_grasp.py](agent/platforms/two_arm_grasp.py)):** One arm holds the bottle steady with enough preload to keep it from spinning while the second arm pinches the cap, turns in wrist-joint ratchet cycles, and lifts the cap free.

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
