# LIBERO regression checks

Run from the repository root. The comparison and unit tests use only Python's standard library.

    python3 -m unittest discover -s scripts/libero/regression -t scripts
    python3 -m scripts.libero.regression.check BASELINE_DIR CANDIDATE_DIR --audit

With --audit the checker exits 1 for any lost success, increased unintended
contact count, or increased fault count on a single case. Missing audits or
inconsistent inputs produce exit 2. Without --audit only success is gated.
A passing comparison only covers the six cases in panel.py. Preserve first attempts.
Keep retries and diagnostic runs in separate directories. Use the same simulator
build, camera settings and timing configuration across runs. The checker validates episode identity and the recorded replay protocol.

## Optional saved-plan simulation

Build the release library and configure LIBERO before running. Numbered
snapshots and saved visual decisions are in fixtures/views/EPISODE/. Supply
--source SOURCE for a different archive in the same layout. The recorded
identifiers and image positions are evaluation inputs only.

    cargo build --release -p fulcrum-mujoco --lib
    PYTHONPATH=.:third_party/LIBERO .venv/bin/python -m scripts.libero.regression.replay NEW_DIR

Use a fresh directory. The default matches observed bounds and stops on ambiguity.
The raw-ID diagnostic deliberately preserves obsolete labels. Earlier archives can
have the same model name for both modes, so keep these runs out of new baselines.

Seeded runs record the plan and snapshot archive digest, binding policy, and seed.
The checker also rejects changes to those fields. Per-case RNG seeds are independent
of panel order. Simulator scheduling and hardware can still vary across runs.
Use the same --seed for repetitions and inspect the saved first camera snapshot.

The control_timings array uses nanoseconds on the local monotonic clock.
tool_ns includes the entire in-process handler. rust_skill_ns sums native skill
transitions within it. first_command_ns starts at action dispatch and ends at the
first simulator command, including a hold. latest_capture_to_command_ns starts at
the most recent MCP view request, which may differ from the planner's source frame
during lookahead. These overlapping intervals must not be added. Saved replies
measure replay overhead and do not measure online model latency.

### Live paired visual events

Build the release MuJoCo library with `cargo build --release -p fulcrum-mujoco --lib`.
Use fresh output directories and run the following from the repository root.
For speed studies, run sequentially, alternate order and repeat seeds.

    export PYTHONPATH=.:third_party/LIBERO
    .venv/bin/python -m scripts.libero.regression.interactive benchmarks/visual_base --baseline
    .venv/bin/python -m scripts.libero.regression.interactive benchmarks/visual_live
    .venv/bin/python -m scripts.libero.regression.compare_live benchmarks/visual_base benchmarks/visual_live

Each AWAIT line gives the request path. Read system.md, N.txt and camera images,
then publish a JSON motion reply by renaming a temporary file to N.json within
240 seconds. Keep context within the episode. The provider uses the in-process
LIBERO MCP tool handler and a file handoff to the visual planner. The planner
wait includes human or agent scheduling. These calls have no token meter.
Snapshot and reply bytes exclude the common system instructions and transport.
The two runs share no learned routes. Keep both folders for video playback.

For a paired extension, use `--layout-seed 841 --extra-only` on the old build
and `--layout-seed 841` on the candidate. This selects two tasks without replacement
and a non-panel initial state for each from LIBERO's first 50 layouts.
Use a fresh directory per build. Compare the historical six and the additional
baseline directory with the candidate using

    .venv/bin/python -m scripts.libero.regression.compare_live benchmarks/visual_live benchmarks/feedback_new --extra-baseline benchmarks/feedback_old --label Feedback

The six historical episodes and two fresh baselines have different machine load.
Use simulation steps as well as elapsed time. Keep unsuccessful first attempts.
