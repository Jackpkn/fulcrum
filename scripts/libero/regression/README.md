# LIBERO regression checks

Run from the repository root. The comparison and unit tests use only Python's standard library.

    python3 -m unittest discover -s scripts/libero/regression -t scripts
    python3 -m scripts.libero.regression.check BASELINE_DIR CANDIDATE_DIR

The checker exits 1 for any lost success and 2 for missing or inconsistent results.
A passing comparison only covers the six cases in panel.py. Preserve first attempts.
Keep retries and diagnostic runs in separate directories. Use the same simulator
build, camera settings and timing configuration across runs. The checker only
validates the episode keys, outcome type, model, mode and MCP flag.

## Optional saved-plan simulation

Requires the local motion-program version of agent.benchmark_runner, the native
library, LIBERO and an archive of numbered visual snapshots and decisions under
SOURCE/views/EPISODE/. These assets are separate from the checker.

    PYTHONPATH=.:third_party/LIBERO .venv/bin/python -m scripts.libero.regression.replay NEW_DIR --source SOURCE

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
