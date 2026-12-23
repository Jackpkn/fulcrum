# Current experiment

## Fulcrum engine upgrades (Engine 1–4) · f57fe58

Unified `main` and `restore-f6bf845` at `d70b0fa`, then shipped all four
core Fulcrum Rust engine upgrades cleanly on `main` without VLM/VLA training or
scene-specific shortcuts:

1. **Engine 1 — Robust `10 mm` noisy, nested & transparent RGB-D perception (`fb07b9c`):**
   Added adaptive bilateral depth denoising, MAD sensor noise estimation, sparse
   3D speckle voxel pruning (`crates/fulcrum-memory/src/denoise.rs`), and
   missing-depth specular/transparent surface recovery
   (`crates/fulcrum-memory/src/transparent.rs`), wired end-to-end into
   `perceive_from_depth_frames` and MuJoCo depth simulation.
2. **Engine 2 — Held payload geometry, active wrist fallback & push/contact upgrades (`11bbfb3`):**
   Added shape-aware `HeldVolume` collision capsules (flat disks, elongated axes,
   compact blocks), held self-shadow attribution in `ObstacleSet::rebuild`,
   upper-crown centering for tall/curved objects, partial palm-occlusion
   stationary guards in `ObjectTracker`, and active on-demand `wrist_cam`
   fallback when fixed cameras lose tracked slots.
3. **Engine 3 & 4 — Active `wrist_cam` inspection + persistent `<plan>` & relation ledger (`f57fe58`):**
   Added `CommandOp::InspectView` (`execute_inspect_view`, `inspect_wrist` MCP
   tool, `inspect_anchor` persistence, `VisibilityGrid` table-floor exclusion and
   traversed-free retention, plus post-grasp `WorldMemory`/`ObstacleSet` resync
   before `pick_lift`) alongside `WorldLedger` (`crates/fulcrum-mcp/src/ledger.rs`)
   for `set_plan`, `update_plan_step`, `CLEAR`/`BLOCKED` predicates, and
   `STORED_INSIDE` containment permanence across occlusion.

Tested at `f57fe58` (`cargo build --release --workspace` 0 warnings;
`cargo test --release --workspace -- --test-threads=1` and
`PYTHONPATH=. .venv/bin/pytest agent/tests/test_cap_sensing.py real2sim/tests -q`):

- `fulcrum-control`: `79/79` unit (`src/lib.rs`) + `4/4` (`panda_motion`) passed
- `fulcrum-memory`: `35/35` passed
- `fulcrum-mujoco`: `16/16` unit (including `active_wrist_inspection_reveals_occluded_object_inside_cluttered_pocket`
  and `noisy_10mm_depth_raycast_pick_and_carry_succeeds_in_mujoco`), `disturbance_matrix`
  `1/1` (`adapted=24/32`), `object_zoo` `1/1` (`succeeded=12/18`), and
  `safety_certification` `2/2` passed (`ompl_fallback` `0` without `--features ompl`)
- `fulcrum-mcp`: `4/4` unit + `7/7` `e2e_daemon_mcp` (including `e2e_wrist_inspection_and_long_horizon_plan_ledger`) passed
- `fulcrum-real2sim` `3/3`, `fulcrum-shm` `3/3`, `fulcrum-simd` `2/2`, `fulcrum-types` `4/4` passed
- Python (`agent/tests/test_cap_sensing.py`, `real2sim/tests`): `18 passed`

Unresolved risks & next step:
- In `object_zoo` (`12/18`), `orange/Push` (`SweptCollision`), `banana/Push`
  (`TrackingLost`), `can/{Pick,Carry}` (`ForceLimitExceeded(35.03N)` near jaw
  capacity with full pad insert), and ungraspable `plate/{Pick,StackOnTwin}`
  (`UnreachablePose`) still fail cleanly via `SafeFault`.
- Next: wire the `object_zoo` `plate` edge-scoop / rim-grasp fallback and tune
  `can` jaw-Rim approach force margin without regressing `tall_blocker` (`e2e_daemon_mcp`),
  or run the live VLM trial via `fulcrum-mcp` + `fulcrum_daemon` on a multi-step
  occluded container task (`inspect_wrist` -> `set_plan` -> `carry`).

## Oak two-arm bottle bracing · 9601236

[Seed 72819](../validation/oak-caps-72819.json) · [Seed 91403](../validation/oak-caps-91403.json)
· [Seed 50317](../validation/oak-caps-50317.json) · Tested at `9601236`:
`27/27` (`9/9` per seed) first-attempt openings with `0` retries and `0/27`
false releases (`held clear` always matched `opened=true`), keeping bottle tilt
within `0.13–0.37°` even on high-torque caps (`0.274–0.292 Nm`). Ten unit tests
in `agent/tests/test_cap_sensing.py` and six `panda_pair` unit tests in
`fulcrum-control` (`cargo test --release -p fulcrum-control --lib panda_pair`)
pass after `caa6ab2` / `9601236`.

`panda_reach` accepts optional 6-DOF tool quaternions (`quats`), allowing
`scripts/panda/oak_open.py` to pinch the cap vertically with the left arm while
the right arm approaches horizontally from `+X` (`+1.5°` yaw, `80 mm` open
jaws, `+15 mm` East standoff derived from depth via `detect_brace_target`) and
clamps the bottle body below the shoulder before axial preload and unscrewing.
Unbracing releases cleanly after cap lift and before retry rescans. Next, move
to the core Fulcrum Rust engine bottlenecks in `docs/validation/control.md`
(closing the dead-code warning in `unscrew.rs`, RGB-D clustering/depth noise on
YCB-V, and contact/release handling).


**Updated 20 December 2026 · Open · Real-time manipulation and world model**

[Accepted architecture](fulcrum.md) · [Validation record](../validation/control.md)
· [Regression commands](../../scripts/libero/regression/README.md)

## Resume here

### Oak opening · 9961baf

Original oak XML has a rigid cap. The optional variant reuses the YCB tendon
model (4 mm pitch, 12 mm travel, 0.2 Nm resistance) with slide armature,
explicit cap-to-bottle collisions, elliptic contacts and impratio 100.
The cap follows the bottle tilt even after thread release. No tamper seal.
Use the paired binaries below and a graphics context. For a fresh run use
`.venv/bin/python -m scripts.panda.oak_open benchmarks/oak/open10 --cap 281 86`,
then `.venv/bin/python -m scripts.panda.oak_open_audit benchmarks/oak/open10`
and `.venv/bin/python -m scripts.panda.oak_video --threaded open10`.

Development on one layout with manual pixel selection. Early trials slipped,
tipped or spun the bottle. Discard open5 as a physics error (missing parent
collision). Open6 pulled the bottle, open7 stopped at 2.804 turns. Open8
with prior depth and open9 with fresh depth cleared the neck and held the cap
aside. Open9 peaked at 3.246 turns, ending 76.1 mm up and 121.6 mm lateral
with maximum bottle tilt 1.32 degrees. Local videos in benchmarks/oak/wide.
22 targeted tests passed. No hardware, OMPL, training or live VLM involved.
Rust provides paired IK. Python sequences five wrist strokes with axial
feedback. The preview omits the live correction and scene objects.
Next vary resistance and pose, detect release from sensors instead of
assuming a fixed stroke count, and test failure recovery.


### Oak cup placement · 231ee6d

Right arm, original oak simulation, hand-selected camera pixels. With the paired
binaries built as below, run `.venv/bin/python -m scripts.panda.oak_cup benchmarks/oak/cup3 --cup 330 253 --handle 329 290 --box 258 279`.
Use `scripts.panda.oak_cup_audit benchmarks/oak/cup3` and
`scripts.panda.oak_video cup3` as Python modules for scoring and HD replay.

The first attempt cup1 placed the cup but brushed the basket. Checking measured
table space for the opening fingers shifted the release 50 mm farther right
on cup2. The same saved depth frame was used for both. Cup2 lifted 45.6 mm,
settled 230.2 mm camera-right of the box with 2.1 mm offset on the other axis,
and recorded only finger-to-mug robot contacts. 20 targeted tests passed.
Local videos in benchmarks/oak/wide. These are two trials of one layout.
Grasp offsets and clearance sizes are heuristic. Next vary handle direction
and clutter, measuring unintended contact and release drift separately.


### Oak bottle insertion · 3fd635f

Run `.venv/bin/python -m scripts.panda.oak_insert benchmarks/oak/new --cap 281 86 --rim 246 179`
after building the paired binaries below. Add `--brace` in a separate folder.
Use `.venv/bin/python -m scripts.panda.oak_review benchmarks/oak/new` for offline video and scoring.
Tests used the same saved depth frame, manually chosen pixels and original rigid
models. The pixel arguments were extracted after testing and reproduce the same
3D measurements. Rust paired IK with Python sequencing, no OMPL or live VLM.

Local trials in benchmarks/oak. First lift1 slipped during transfer. A deeper
pinch and faster motion in lift2 lifted 184.7 mm but seated only about 23 mm
into the 155.4 mm jar, supported by walls. The bottle body spans 80.8 mm,
wider than the modeled neck. Paired1 gripped the rim but the arms collided and
the bottle fell. Restoring inter-arm preview blocked the conflicting approach
in paired2 and paired3. Lift3 incorrectly rejected closing on empty pad geometry.
Using the wider measured or commanded aperture for preview reproduced lift2
exactly in lift4. No full insertion. The empty workcell preview omits carried
geometry. Next check size compatibility before grasp and include payload in
paired clearance. This is a fixed-layout simulation diagnostic only.

### Oak tabletop · paired reach check at 0bd1c86

Build with `cargo build --release -p fulcrum-control --bin panda_reach -p fulcrum-mujoco --bin panda_model`.
Run `.venv/bin/python -m scripts.panda.oak_reach benchmarks/oak/repeat1` with a new output directory.
The original oak XML has six free objects and no arms. The wrapper adds two
fixed-base Panda models with finger grippers. In the first run (local
`benchmarks/oak/first/reach.mp4` and `results.json`), the Rust paired IK path
and camera-based preview took 407 ms and 205 ms including process startup for
jar/mug and box/can respectively. Both hover reaches and both returns settled
within 0.05 mm of commanded tool targets with no recorded robot contacts.
The coincident-goal test rejected both arcs at wrist link 6. 19 focused Python
tests passed. This did not exercise OMPL or object pickup.

Pixel selections were made manually from a fixed overhead view. The single
depth snapshot has a renderer precision warning and a cropped field of view.
The preview samples observed surfaces and an empty calibrated workcell. It
does not certify unseen obstacles. Contact pairs and tool errors are evaluation
only. Next test a measured grasp and lift, updating depth after interactions.


### Optional native OMPL fallback · 137ff70

The native GlobalPlanner can exhaust its search on a blocked direct segment.
Build with feature `ompl` and explicitly call `GlobalPlanner::set_ompl_budget`
with a nonzero Duration to add a single-threaded OMPL RRTConnect search
after native exhaustion. Default is off. The budget covers additional search,
not a hard end-to-end deadline. No ROS, MoveIt or VAMP. Tested on Apple Silicon
with Homebrew OMPL 2.0.3 (`brew install ompl`, or set OMPL_PREFIX to a compatible
installation). The Rust scene, held volume and verifier are reused for candidate
checks and returned edges. This does not change the LIBERO waypoint adapter.

`cargo test -p fulcrum-mujoco --features ompl --test ompl_fallback --test safety_certification`
passed three checks. A simulated palm obstruction forced a detour with native
search iterations set to zero. A point at the tool reference alone did not block
the goal, so the fixture now verifies the obstacle actually intersects the palm.
No physical execution. `cargo test -p fulcrum-control --lib` passed 77 checks.

Next compare native-only and OMPL-only detours on matched blocked reaches,
with equal time budgets and repeated seeds. Measure verified paths, planning
time and contact-free execution before enabling any fallback by default.

### Transfer review · selected known layouts

[Results by revision](../validation/libero100/transfer-review.csv). Local gallery
benchmarks/held955/index.html has 19 duration-checked videos. Preserve the
original 69/100. Interactive MCP at 955b353 reached 2/3 vs 1/3 on 53d15c4,
6 vs 10 requests. Scheduling and different agent decisions confound timing.
Usage unmetered. Earlier interrupted 075 remains in transfer955 outside scores.
083 needed the agent to correct the plate ID. Optional image bounds reject
inconsistent IDs. 091 retained both mugs with 4.472 s overlap. 075 stalled
again after one held transfer recovery. SweptCollision can denote a stall
even with clear preflight and zero audited contacts.

38d1956 sequential single-worker saved first decisions, 040/043/059/060/075/083,
passed 4/6 with reset and 4/6 with shared experience. Five changed sectors.
Both missed 075 and 083, including the archived wrong plate. Zero live requests.

30b8863 preserves projected coordinates on unchanged text retries. 77 Rust and
53 focused Python checks passed. Separate 075 reset with agent-selected inward
rim grip reached the goal, but PlacementUnverified and two bowl-to-bowl flags
during retract and idle remain. No autonomous grip change demonstrated.
Next compare pre-pick Rust candidate ranking by clearance through the entire
transfer against current ranking on these layouts. Inspect release verification
and retain raw contact flags. Validate on fresh layouts before generalizing.

### Adaptive D · live LIBERO panel at 53d15c4

[Manifest](../validation/libero100/adaptive/manifest.json) · [Scores](../validation/libero100/adaptive/scores.csv).
Cold shared SQLite database, seven workers, 596 recorded layouts excluded
before freezing seed 923718. All task IDs previously encountered. 100 new
task/layout pairs, 91 distinct instruction strings. Existing provider and backend
edits retained. Interactive MCP visual decisions were made by the agent, sometimes
batched. The call count measures planner requests, not API inference or billing.
The agent selected different strategies from the prior run. No model training.

69/100 goals, 37 successes free of contact flags, 147 flags across 53 episodes.
177 requests, 38 multi-request episodes, 8 with overlap (105.614 s total),
2 accepted continuations, 6 discarded. Wall median 52.76 s including interactive
scheduling, local median 17.684 s excluding unoverlapped planner wait. Cost and
tokens unmetered. All 100 videos probed and archive checked. Local gallery
benchmarks/adaptiveD/index.html and archive benchmarks/adaptiveD.zip.
The earlier four-worker one-request panel reached 54/100. On 76 shared task IDs
the scores were 41 then 55, with different layouts. No causal improvement claim.
76 controller tests and 50 targeted Python checks passed including report tests.

Review 091 for accepted lookahead, 068 for clearing a blocked drawer, 057
for stale stove identity and 083 for a planner binding the wrong destination.
The planning vocabulary cannot independently place after a blocked transfer.
Next test a bounded held-object recovery against the same saved failure frames
and compare identical layouts with matched worker counts and memory ablation.

### Six execution priorities · saved LIBERO programs

At d95a4fe a transient placement dropout triggers one observation cycle
and restarts the two-sample check. Persistent missing evidence remains a
fault. Rim carry retries advance the pinch rank. Only verified placement
earns positive grip and route credit. Existing scores were not migrated.
6e782da ranks continuous straight-segment axis-aligned payload clearance
ahead of prior route preferences. This assumes fixed orientation and static
boxes. The independent arm and payload sweep still decides feasibility.

6b65b8d checks shared destinations across steps, retains measured failures
after unrelated progress and starts eligible continuation requests earlier
while the approved prefix runs. A simulated planner reproduced execution
after a missing destination before the fix. Planner overlap is tested with
a stub. The one-request replay protocol does not exercise live lookahead.
f8776f6 requests fresh wrist evidence for eligible ambiguous placements.
Do not count an overhead merge or a release hint as a verified placement.

109 Rust control, Panda and memory tests passed. 136 Python tests passed
on the pre-wrist build with local graphics enabled. 56 focused Python tests
passed after the wrist change. Preserve existing local provider and backend
edits when reproducing this run.

[Matched replays](../validation/libero100/release-replays.csv) use the
hundred runner with --replay benchmarks/hundred1 --only 0 1 2 3 5 6 8 10 14 23.
Local gallery at benchmarks/reviewf8776f6/index.html. Both builds reached
5/10 goals, with 13 contact flags, seven unverified placements (three
scored successful) and one stale plan. No outcome changed with wrist
fallback. Median wall time 7.975 vs 6.525 s under variable concurrent load.
Zero live calls. The original three successes persisted. Cases 3 and 8
already recovered in earlier diagnostics, so no new gain established.
Next capture paired depth and failed fit reasons for cases 0, 1, 3, 5,
10, 14 and 23 before changing the geometric verifier. Test async overlap
and memory benefit separately with repeated live observations.

### Disturbance checks · 6b99e3d and 80b5848

The torque executor used to accept excessive upward force as touchdown
and ignore nonfinite feedback in the reflex check. Both failures reproduced
before the fix. Seed momentum before movement, check the latest jaw width,
and prioritize faults. Invalid state or a stalled/skipped synchronous step
returns EmergencyStop without computing a hold from corrupt samples.
Joint residuals above actuator ratings catch gross anomalies only.
A synthetic first-step impulse invisible to the wrist projection tripped
this check. No human contact threshold or hardware stop was validated.

The dual Panda moving lift now requires distinct depth peaks during
descent and before pinch. 100 seeded synthetic velocity traces covered
removal, reappearance, blank, delayed and expired frames. The assumed
5 mm horizontal gate can refuse occluded valid picks or confuse a substitute.
71 control, 4 Panda binary, 30 memory and 18 Python Panda tests passed.
No new LIBERO score or live VLM trial. Next run matched moving lift scenes
with camera dropouts and target substitutions in simulation. Measure false
stops, time from disturbance to interruption and residual travel. Check
the backend watchdog separately before any hardware use.

### LIBERO 100 · live MCP

[Manifest](../validation/libero100/manifest.json) · [First scores](../validation/libero100/scores.csv)
· [Separate diagnostics](../validation/libero100/diagnostics.csv) · [Runner](../../scripts/libero/hundred/README.md).
Local gallery at `benchmarks/hundred1/index.html`. Extract `benchmarks/libero100.zip`
and open hundred1/index.html for offline review.

The panel was frozen on 8eca28a with the e209ce0 runner in progress.
Existing local controller and provider edits were preserved. All 130 installed
suite/task IDs had local records. Sampling excluded 496 recorded layout tuples.
100 distinct task IDs, 86 distinct instruction texts, no claim of unseen goals.
The first 63 scores are in hundred1. Four observations interrupted before
any reply were reacquired at the same seeds. Cases 63–99 are in hundred2.
The first panel used the pre-fix binary. Each episode ran one agent-selected
visual program via the in-process MCP server with isolated route memory.
No training. Simulator goals were scored independently.

54/100, 100 visual calls, median local duration 7.40 s, mean 8.02 s,
mean wall duration 21.32 s including agent scheduling. Four parallel workers.
89 audit flags across 43 episodes. 32 successful episodes had no flags.
19 failures ended with unverified placement. That observation alone cannot
distinguish failed execution from an occluded release or wrong identification.

At 61c42bf the drawer backs out before lifting. Three single-drawer live
retries passed. On case 006 the drawer opened but the bowl track was lost.
At 62421f4 the retry logic changes rim sectors after a miss and permits
a handle-to-rim change on measured wide openings. Two of four selected
live retries passed. Both retained contact warnings and unverified placement.
The two pan-to-shelf retries failed. 14 separate saved-program replays
included four previously passing bowl controls, all four still passing.
The combined build has no fresh 100-case score. 66 Rust control tests and
48 targeted Python tests passed. Report tooling at d0c0b2c.

Next measure a second independent view for ambiguous releases before
continuing a queued action. Test false positives with empty and wrong-object
controls. Keep subsequent evaluations on new states, separate from retries.

### Two-finger cloth entry · 566f3b7 and f93b135

Use fresh seeds for evaluation. Reserve each new run with
`PYTHONPATH=. .venv/bin/python scripts/panda_panel.py --unseen JOB.json`
after a camera scan and visual assignment. The guard checks local Panda
requests and reservations only. A different layout in this workcell is
still the same family of simulated fabric. Separate historical regression
runs from unseen results and preserve failed first attempts.

[Six distinct trials](../validation/edge-trials.json) · local recordings in
`benchmarks/panda_lab/edge-trials.html`. All used two articulated Pandas and
standard box pads. No suction. The initial development slide hit a pad load
limit. At b626db7 short increments led to a shirt test lift and rejected fold
paths, and the towel missed one pinch. An intermediate shirt hit an approach
joint limit. The final two fresh shirts both passed the 24 mm proof lift and
executed the first transfer after candidate rejections. Neither completed a
fold. Both stopped on residual load. One also recorded finger-back contact.
The pad readings do not establish that a finger slid under a single layer.
The material is still a single triangulated sheet with varied pattern and
friction. Four motion tests and 24 targeted Python tests passed.

Next distinguish residual one-sided drape from bilateral pinching with
fresh views and pad loads before moving. Keep the loaded-retreat stop.
No inference about physical table contact safety follows from these runs.

### Feedback trials · fd1d8fd

Architecture unchanged. Rust rejects near-tied local matches, checks for jaw
opening before retracting and checks visible support placements twice across
three simulation steps. An exposed shallow support can supply local RGB-D
evidence when segmentation merges the load with its base. Wrist evidence is
single-use. The fit assumes one load and a roughly centered footprint. It
cannot establish unique identity in clutter. Geometry is a proxy for support,
not a direct contact measurement. Relative placements still lack this check.

[LIBERO pairs](../validation/feedback-libero.json) · [Panda requests and results](../validation/feedback-panda.json).
Use the regression README for commands. The local gallery is
`benchmarks/feedback_final/index.html`. First pass at b9cd180 is in
`benchmarks/feedback_new`. Baseline uses the preceding visual events panel
and two fresh pre-change trials at layout seed 841. The live planner used
the in-process MCP handler, matching motion intents on paired camera views.
Existing uncommitted controller edits remained present.

Both versions scored 6/6 on the frozen panel and 1/2 on added layouts.
LIBERO 10 task 6 layout 14 failed even though the overhead view appeared to
satisfy the request. No individual predicate failure was established.
The first pass still had seven verification faults. Final faults fell to five,
all can placements. Moka and both mug placements gained verification, while
the single-can trial lost it when a wrist frame could no longer count twice.
19 contact flags and 14 planner replies per version. Simulation steps rose
from 3508 to 3523. Local time fell from 151.86 to 112.72 s under different
machine loads. This is not evidence of a robot speed gain.

Separate articulated Panda MCP probes completed egg and delayed conveyor
lift sequences. Cap retention was unverified and the two-finger shirt test
lost contact on the corner lift. These exercise a separate controller.
64 control, 9 tracker and 71 targeted Python tests passed. Next collect
a second fresh wrist view before withdrawal, test hidden and wrong-object
negative controls, and isolate the failed relative placement on layout 14.
Keep simulation scoring outside the controller.

### LIBERO visual events · 5aaa58c

Keep the accepted architecture. Opt-in Rust tile updates use the previous
fixed-view depth as a static prediction. The full sensor grid is scanned at
observation boundaries. Only dirty tiles rebuild RGB-D means. Camera motion
invalidates the cache. Changed depth cannot distinguish occlusion from motion.
The planning bridge renders on demand. Same-observation text reuse requires a
stateful planner and was covered by tests only. Fresh observations still send
both views. Contact-dependent continuations wait for the outcome.

[Paired data](../validation/visual-events.json) · local gallery at
`benchmarks/visual_live/index.html`. Both live interactive MCP runs used the
same working tree including pre-existing controller edits, seed 0 and initial
state 3. The baseline disabled visual events. Both scored 6/6 with identical
video bytes and 2,461 simulation steps each. Calls fell from 11 to 9 by avoiding
two discarded replies. Both recorded four unverified placements and 12 contact
flags. Shared-machine runs took 198.07 versus 212.00 seconds including operator
handoffs, 114.16 versus 113.05 excluding non-overlapping planner wait. No
reliable speedup or token measurement. Two native tests and 46 targeted Python
tests passed. Next, investigate basket contact and placement verification on
fresh layouts before promoting the flag. Measure sequential runs in both orders.

### Prior cloth work

The cloth work stopped at two-finger cloth release on two simulated Franka
arms. Both garments remained loaded after the test lift failed. A previous
retreat dragged the cloth. The current controller stops before retreat. Neither
case completed a fold. The approved scope is simulation and recorded cameras.

### Wrist RGB comparison · 442aecf

The optional hand-mounted RGB cameras follow the moving wrists. The
[DROID Franka assembly](https://droid-dataset.github.io/droid/hardware-setup/assembly.html)
provides a hardware precedent. Our virtual camera poses are illustrative.
The simulation does not model bracket collisions, camera mass or wiring.
The overhead sensor still supplies the planning view.

    PYTHONPATH=. .venv/bin/python scripts/panda_panel.py --wrist-rgb scripts/panda/fixtures/shirt.json scripts/panda/fixtures/towel.json

Omit the flag for the original run. MCP panda_scan and panda_run take
`wrist_rgb: true` and return overhead, left and right images in that order.
The controller receives image motion alongside contact feedback, with no
authority for flow to change commands. The feature is off by default.

| Fixture | First weak grip tick / image tick | Median rendering and flow per pair | Wrist run directory | Baseline directory |
|---|---|---|---|---|
| Shirt | left 675 / 675 | 32.71 ms | 33155a824a484ed0a9edad4c66f737c5 | becfef95a32546899acfbf28220ce0c1 |
| Towel | right 684 / 680 | 31.16 ms | 20b2b631e1da4e9ea2da567c9ecfac42 | 232d1a3266bd4d7099783615fe4b48ad |

Both comparisons used saved MCP decisions. Under benchmarks/panda_lab each
run has a run.mp4 and trace.json. Wrist runs include wrist_contact_change
events in metrics.json. Both delivered 148 paired samples at 20 Hz simulation
time. Joint, aperture, contact and phase histories matched the baseline
exactly. Both stopped with fabric still on a finger. The shirt's weak hand
had only four tracked points and the other hand had larger image motion.
Flow includes viewpoint motion. It cannot independently establish slip.
The renderer warned about reduced depth accuracy on this graphics backend.

Start with [fabric control](../../crates/fulcrum-control/src/bin/panda_motion/fabric.rs)
and [feedback](../../crates/fulcrum-control/src/bin/panda_motion/main.rs)
at commit `1b0864c`. The MCP simulation bridge is in `700dc8a`.
The release check requires five consecutive samples with all four absolute
pad loads below 0.07 N within 20 samples. These are simulation settings.

| Case | First hand below contact threshold during proof lift | Final pad readings during release confirmation, left pair then right pair (N) | Local trace directory under benchmarks/panda_lab |
|---|---|---|---|
| Shirt, seed 913958 | Left | 0.423, 0.002 / 0.063, 0.413 | ded78dd4e31e4317b19e9f83aef2802c |
| Towel, seed 357001 | Right | 0.661, 0.462 / 0.000, 0.587 | 6b9964365c674a6a97d84dc4d97d8db7 |

Each directory contains trace.json, request.json, result.json and run.mp4.
The logs and videos are local. The saved camera decisions are tracked test fixtures.

```sh
cargo build --release --bin panda_model --bin panda_motion
PYTHONPATH=. .venv/bin/python scripts/panda_panel.py scripts/panda/fixtures/shirt.json scripts/panda/fixtures/towel.json
```

## Next experiment

1. Compare local motion against the expected optical motion of the support
   using camera calibration and measured joint displacement during the proof
   lift. Reject weak or ambiguous evidence. Evaluate on the saved traces
   before changing grip or release commands.
2. Test whether one hand loses its pinch while the other still carries tension.
   Check alternatives including table pressure and fabric wrapped around the
   outer pad. The traces alone do not identify the cause.
3. Test a bounded response in Rust for asymmetric loading. Use the same
   controller for both hands. Preserve overload and release checks. No adhesion,
   attachment, object IDs, seed branches or threshold relaxation to gain a pass.
4. Verify no loaded retreat, no garment drag and independent visual confirmation
   of the requested final geometry. A correct stop still counts as a failed fold.
   Keep failure videos. Repeat on unseen layouts before claiming generalization.

## Regression evidence to preserve

- Seeded LIBERO A scored 4/6. B, C and D each scored 6/6 on the same saved
  decisions. D still had 12 contact flags and four unverified placements.
  Use the [audit comparison](../../scripts/libero/regression/check.py) with
  `--audit`. The local reference is `benchmarks/seeded_panel_d`.
- The moving conveyor lift reached proof hold on seed 849899. A single replay
  does not establish moving-target reliability.
- Recorded YCB-V perception localized 47/84 visible objects within 4 cm.
  Keep nested plate verification covered by the Rust tracker and Python YCB
  tests. Full LIBERO-PRO, live-model timing and physical validation remain open.

When work resumes, update this file with the tested revision, result, failure
artifacts and next experiment. Keep the accepted architecture stable.
