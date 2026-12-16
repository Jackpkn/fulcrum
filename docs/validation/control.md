# Fulcrum control validation, 16 December 2026

## Scope

Local development runs used a working tree with additional provider and backend edits.
No physical arm was connected. Scoring used official simulator goals or offline dataset
annotations. Neither source supplies the camera tracker with object identities.
All planner decisions in the panel came from saved replies. No live inference or policy
training took place. This evaluates execution on known cases. It cannot establish
performance on unseen tasks, parity with a VLA, or RoboLive's real-time benchmark.

## LIBERO

Reproduce using the [frozen panel instructions](../../scripts/libero/regression/README.md).
The panel uses initial state 3 and RNG seed 0. Three successive runs (B, C and D)
passed the same six cases after the recovery and clearance changes. These runs
share layouts and are not 18 independent examples. A ran before those changes.
D used the committed fixtures and the nested-support fix.

| Suite and task | A | D | D wall seconds | D contact flags | D verification faults |
|---|---|---|---:|---:|---:|
| 90 / 46 soup | pass | pass | 9.58 | 2 | 0 |
| 90 / 6 bottom drawer | fail | pass | 25.26 | 0 | 0 |
| 90 / 14 middle bowl | pass | pass | 11.98 | 0 | 0 |
| 90 / 19 moka pot | pass | pass | 14.59 | 3 | 1 |
| 10 / 0 two groceries | pass | pass | 23.11 | 7 | 2 |
| 10 / 6 mug and pudding | fail | pass | 19.75 | 0 | 1 |

The four internal placement checks remained uncertain. Contact counts are audit
events, potentially repeated across phases. They are not counts of distinct crashes.
The drawer controller backed out before attempting a different angle. The pudding
placement used the loaded plate's combined envelope to clear the mug.

D median local timings were 57.558 ms for 15 MCP captures, 0.073 ms for 14 tag
assignments, 94.498 ms from the latest capture request to the first command
across nine actions, and 2.411 ms of native skill transitions per action.
The last two measure different intervals. Neither is the duration of an entire
motion. Simulator rendering and concurrent workloads affect wall times.

## Two articulated Panda arms

Saved camera plans drove a conveyor lift (seed 849899), a two-stage shirt fold
(913958) and a towel fold (357001). The lift reached proof hold without a logged
hit or simulated break. The two cloth cases used finger contact. Both failed at
release verification before completing a fold. An earlier recovery dragged fabric.
The revised release requires five consecutive low-load readings on all four pads
before retreat. Finger-back contacts remain a problem. The simulator reported
limited depth accuracy on this graphics backend.

## Recorded cameras

    .venv/bin/python -m agent.real_rgbd_eval --format bop --data third_party/real_rgbd/ycbv/test --meshes third_party/real_rgbd/ycbv/models --out benchmarks/camera_validation --prefix ycbv --every 15 --limit 24

Across 24 YCB-V frames from five scenes, the baseline localized 47 of 84 visible
objects within 4 cm in the horizontal plane. Median extraction was 8.8 ms.
With 10 mm simulated depth noise, 32 were localized. Dataset metadata was
corrected after evaluation. These frames test perception only.

## Remaining evidence

To evaluate the research target, use fresh decisions on held-out LIBERO-PRO
episodes at a continuous 20 Hz, include model time and idle time, and record time
to first success at the paper's deadlines. Keep historical replays separate.
Report first attempts and each recovery. Require a separate moving-object panel
before drawing conclusions from a single conveyor lift.
