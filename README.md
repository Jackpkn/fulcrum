<div align="center">

<h1>Fulcrum</h1>

<p><strong>A zero-training robot harness and 1,000 Hz Rust control engine for pretrained VLMs and coding agents.</strong></p>

<p>
  <img src="https://img.shields.io/badge/Control_Loop-1%2C000_Hz_Rust-3fb950?style=flat-square" alt="1,000 Hz Rust">
  <img src="https://img.shields.io/badge/MCP-26_Native_Tools-58a6ff?style=flat-square" alt="26 Native MCP Tools">
  <img src="https://img.shields.io/badge/Model_Weights-Frozen_(Zero_Training)-a371f7?style=flat-square" alt="Zero Model Training">
  <img src="https://img.shields.io/badge/Swept_Math-C11_%2B_ARM64_NEON-f0883e?style=flat-square" alt="SIMD C11 and ARM64 NEON">
</p>

<p>
  <img src="assets/diagrams/hero_overview.svg" alt="Fulcrum Architecture Overview" width="100%">
</p>

<p>
  Connect any frozen vision-language model (Claude Code, Antigravity, Cursor, Gemini, or GPT) over MCP.<br>
  The AI decides <em>what</em> happens next; Fulcrum runs 3D vision, whole-arm motion planning, disturbance tracking, and 1 ms safety brakes locally.
</p>

<p>
  <a href="#demos">Demos</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#memory-and-safety">Memory &amp; safety</a> ·
  <a href="#quickstart">Quickstart</a>
</p>

</div>

---

<h2 id="demos">Demos</h2>

All runs below execute directly from calibrated perception, native skills, and Rust motor control without fine-tuning model weights. Click any card for the full-speed MP4 video.

<table>
  <tr>
    <td width="50%" align="center">
      <a href="videos/open_bottle/two_arm_success.mp4">
        <img src="assets/demos/two_arm_bottle.gif" alt="Dual-arm bottle unscrewing" width="100%">
      </a>
      <br>
      <sub><b>Dual-arm bottle opening</b> · Left arm holds preload against spin while the right arm ratchets the cap clear (<a href="videos/open_bottle/two_arm_success.mp4">MP4</a>)</sub>
    </td>
    <td width="50%" align="center">
      <a href="videos/fulcrum_libero_long_10of10_reel.mp4">
        <img src="assets/demos/libero_long.gif" alt="LIBERO-Long 10-task benchmark reel" width="100%">
      </a>
      <br>
      <sub><b>LIBERO-Long 10-task reel</b> · Pure RGB-D object discovery, rim and cavity checks, and safe sequencing (<a href="videos/fulcrum_libero_long_10of10_reel.mp4">MP4</a>)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="videos/ycb_real_plate_stack_banana_orange_1x.mp4">
        <img src="assets/demos/ycb_stack.gif" alt="Scanned YCB plate stack, banana grasp, rolling orange" width="100%">
      </a>
      <br>
      <sub><b>Irregular YCB objects</b> · Concentric ceramic plates, curved banana waist grasp, and zero-drop orange transfer (<a href="videos/ycb_real_plate_stack_banana_orange_1x.mp4">MP4</a>)</sub>
    </td>
    <td width="50%" align="center">
      <a href="videos/fulcrum_panda_rgbd_benchmark.mp4">
        <img src="assets/demos/rgbd_arena.gif" alt="Open-world RGB-D tabletop benchmark" width="100%">
      </a>
      <br>
      <sub><b>Open-world RGB-D arena</b> · Unknown cluster discovery, wide crate push, rotated drawer pull, pour, and wrist-aligned pick (<a href="videos/fulcrum_panda_rgbd_benchmark.mp4">MP4</a>)</sub>
    </td>
  </tr>
</table>

<details>
<summary>Watch full-length MP4 players inline</summary>

Two-arm bottle opening:
<video src="videos/open_bottle/two_arm_success.mp4" controls muted playsinline width="100%"></video>

LIBERO-Long 10-task reel:
<video src="videos/fulcrum_libero_long_10of10_reel.mp4" controls muted playsinline width="100%"></video>

Scanned YCB manipulation:
<video src="videos/ycb_real_plate_stack_banana_orange_1x.mp4" controls muted playsinline width="100%"></video>

Open-world pure RGB-D tabletop benchmark:
<video src="videos/fulcrum_panda_rgbd_benchmark.mp4" controls muted playsinline width="100%"></video>

</details>

<h2 id="capabilities">Capabilities</h2>

| Capability | How Fulcrum handles it |
| --- | --- |
| **Dual-arm coordination** | Runs `bimanual_parallel`, `bimanual_handoff`, and `bimanual_coupled_carry` with cross-arm swept guards |
| **Long-horizon skills** | Discovers objects from multi-view depth, verifies rim or cavity grasps, and tracks step progress across sequences |
| **Irregular geometry** | Handles thin plates, curved fruit, and rolling objects cleanly using shape-aware alignment |
| **Asynchronous execution** | Overlaps VLM planning with 1 kHz arm control (`submit`, `status`, `cancel`) and reconciles delayed steps against live state |
| **Human disturbance recovery** | Re-acquires bumped, slid, rotated, or toppled objects using 3D size and color signatures without waking the AI |
| **Sensorless contact & slip** | Estimates external forces from joint motion (`observer.rs`) to catch touchdown, drawer end stops, and slip with no F/T sensor |
| **Honest safety stops** | Refuses infeasible targets before applying torque, or brakes in 1 ms with typed faults (`BlockedBy`, `UnreachablePose`, `TrackingLost`, `GripperEmpty`, `UnstableStack`, `SweptCollision`, `Cancelled`) |

<h2 id="how-it-works">How it works</h2>

<h3 id="rsi">1. Harness RSI: Pretrain, consolidate, and post-train</h3>

<p>
  <img src="assets/diagrams/rsi_cycle.svg" alt="Fulcrum Three-Stage Harness RSI" width="100%">
</p>

Instead of retraining model weights, Fulcrum improves robot reliability in three stages around any frozen VLM:

1. **Pretrain across tasks:** Builds one shared strategy and reusable tool set (`observe_world`, `capture_view`, `tag_object`, `pick`, `place`, `stack`, `flip`, `push`, `pour`, `pull_articulated`, `press`, `insert`), extracting lessons from execution traces and gating changes against regressions.
2. **Consolidate into self-checking native tools:** Packages repeated multi-step chains into compact native MCP tools like `carry(object, destination)` ([carry.rs](crates/fulcrum-control/src/skills/carry.rs)). Before moving, `carry` runs collision-free inverse kinematics dry runs at grasp and hover poses, executes tracked pick-and-place, verifies the 3D result, and retries once locally if needed. Successful grip forces and clearances persist per object class in `SkillCache` (`~/.fulcrum/skills.json`).
3. **Post-train for target setups:** Keeps model weights and consolidated tools fixed while adapting task strategy using ranked failure clusters (`fulcrum_daemon --report` / `get_harness_report`) and the ratcheted disturbance stress suite (`disturbance_matrix`).

<h3 id="async">2. Asynchronous reasoning and control (<a href="crates/fulcrum-mcp/src/jobs.rs">jobs.rs</a>)</h3>

<p>
  <img src="assets/diagrams/async_architecture.svg" alt="Fulcrum Asynchronous Reasoning and Control" width="100%">
</p>

Slow model thinking should never freeze a physical robot arm, and delayed plans should never undo progress that already happened while the model was thinking:

- **Decoupled rates over shared memory:** A 0.1–2 Hz VLM planner submits skills via `submit` and receives a `job_id` immediately, while 60–200 Hz `WorldMemory` tracks objects over POSIX shared memory and the 1,000 Hz controller moves the arm continuously.
- **Live delayed-plan reconciliation:** Right before every step in `run_plan` (both async `submit` jobs and `execute_plan`), Fulcrum reads live shared memory and skips any step whose goal already holds (for example, skipping `pick` if already holding the target, or skipping `carry` and `stack` when already seated).
- **One-tick cancellation & stall safety:** `cancel` halts the active move in 1 ms via the kernel cancel flag and flushes remaining steps; `emergency_stop` cuts ahead of the queue, and atomic command IDs + SeqLock checks raise `BusStalled` if a daemon stops cleanly.

<h2 id="memory-and-safety">Memory and safety</h2>

| Layer | Component | What it does |
| --- | --- | --- |
| **Memory** (`crates/fulcrum-memory`) | `LiveDisturbanceTracker` | Matches tagged objects by size-sorted 3D extents + RGB signature (`visual_sig`) so moved or toppled objects re-lock automatically |
| **Memory** (`crates/fulcrum-memory`) | `SparseEsdf` + `VisibilityGrid` | Tracks per-object voxel ownership and blocks un-observed blind spots until a second camera view clears them |
| **Memory** (`crates/fulcrum-memory`) | `SkillCache` + `EpisodicDeltaLog` | Persists per-class grip force/clearance priors across restarts and streams recent scene deltas to `observe_world` |
| **Control** (`crates/fulcrum-control`) | `planner.rs` + `swept.rs` | Plans multi-link RRT-Connect paths around clutter with C11 and ARM64 NEON (`crates/fulcrum-simd`) swept collision checks |
| **Control** (`crates/fulcrum-control`) | `fabric.rs` + `shield.rs` + `observer.rs` | Drives 1,000 Hz joint torques, checks 1 ms collision-free brake margins every tick, and detects contact, jams, and slip without an F/T sensor |

<h2 id="quickstart">Quickstart</h2>

```bash
# 1. Build and verify the Rust workspace
cargo build --release --workspace
cargo test --release --workspace -- --test-threads=4

# 2. Start the 1,000 Hz daemon
./target/release/fulcrum_daemon \
  --robot panda \
  --scene benchmark \
  --realtime-scale 0.5 \
  --shm-path /tmp/fulcrum_bus.shm \
  --export-xml /tmp/fulcrum_scene.xml

# 3. Print or write MCP client config (claude, antigravity, or cursor)
python3 scripts/install_mcp.py --client claude
python3 scripts/install_mcp.py --client antigravity --write
```

<details>
<summary>Daemon flags and trace reporting</summary>

- `--robot panda | ur6 | capsule`
- `--scene benchmark | arena | stack | flip | blocker`
- `--perception rgbd | oracle` (`rgbd` uses calibrated depth raycasting with zero ground-truth peeking)
- `--start-untagged` and `--randomize-seed <N>`
- `--trace-log <path>` (default `/tmp/fulcrum_trace.jsonl`)
- `--skill-memory <path>` (default `~/.fulcrum/skills.json`, pass `""` to disable)
- `--report` print ranked failure clusters `(skill, fault, link, stage)` from `--trace-log` and exit
- `cargo test --release -p fulcrum-mujoco --test disturbance_matrix -- --nocapture` run the disturbance ratchet benchmark

</details>
