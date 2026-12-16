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
