# LIBERO live panel

Each case has one interactive visual program, a cold route database and a
separate 5 fps recording. A program can contain several operations. LIBERO
scores success independently. Diagnostics never change the first score.

Build the native library and run from the repository root.

    cargo build --release -p fulcrum-mujoco --lib
    export PYTHONPATH=.:third_party/LIBERO
    .venv/bin/python -m scripts.libero.hundred.run benchmarks/new --freeze 724601
    .venv/bin/python -m scripts.libero.hundred.run benchmarks/new
    .venv/bin/python -m scripts.libero.hundred.report benchmarks/new

Use the interactive handoff in ../regression/README.md. Workers claim cases
with exclusive directory creation. For an interruption preserve the original
folder, copy the manifest to a new folder and use --only with the missing
zero-based indices. Pass both folders to report in the original order.

The sampler checks JSON rows and filenames under benchmarks, videos and the
regression fixtures. It prefers previously unrecorded suite/task IDs and
excludes recorded initial states. This measures novel configurations within
a known simulator. Missing files or unrecorded prior runs cannot be ruled out.
Seed alone cannot reproduce the same panel after history changes. Use a
frozen manifest for matched reruns. Instruction text may recur across scenes.

Use a fresh output root for a visual retry or a replay. Replay matches
measured cluster bounds and uses no new VLM calls. Example for one shard

    .venv/bin/python -m scripts.libero.hundred.run benchmarks/recheck --replay benchmarks/new --only 8 11

Build the local gallery for the December run

    .venv/bin/python -m scripts.libero.hundred.report benchmarks/hundred1 benchmarks/hundred2 --diagnostics benchmarks/hundredFix --live-retries benchmarks/hundredLiveFix

The local duration excludes non-overlapping planner wait and includes
simulation, perception, movement and recording during the episode. Parallel
runs share machine resources. Wall duration includes scheduling and file
handoff. The final event is a controller observation, not causal attribution.

### Adaptive D

Freeze a fresh panel as above. Run the following command for each worker
against the same new output directory with the manifest in place.

    .venv/bin/python -m scripts.libero.hundred.run benchmarks/new --adaptive

This opt-in mode uses a shared routes.sqlite, with ratings read at episode
start. Worker order can affect later episodes. It permits four planner requests
including recovery. Use the interactive MCP handoff for each request. Set more
only for independent continuation with already bound objects. A speculative
response must use names, without tags, pixels or absolute targets. The Rust
policy reserves a request for recovery. Execution still checks live evidence.
Planner requests may be handled in batches. Unknown token and billing fields
remain blank. Run the report module as above to review overlap and contact flags.
Do not mix adaptive and single-request workers in the same directory.

For an experience-only comparison use two new output directories. Run one
worker at a time with the same source and case indices in manifest order.

    .venv/bin/python -m scripts.libero.hundred.run benchmarks/cold --replay benchmarks/adaptiveD --only 40 43 59 60 75 83
    .venv/bin/python -m scripts.libero.hundred.run benchmarks/shared --replay benchmarks/adaptiveD --only 40 43 59 60 75 83 --share-experience

Both arms of the comparison replay only the first decision. The shared run
starts empty and learns across cases. Compare selected sectors and physical
outcomes. A replay does not measure planner inference or recovery decisions.
