"""Run archived visual decisions through the live simulator and MCP execution path."""

import argparse
import json
from pathlib import Path

from .panel import EPISODES, key
from .provider import Replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=Path("benchmarks/fast_mcp"))
    parser.add_argument("--raw-ids", action="store_true", help="Replay stale IDs for diagnostics")
    parser.add_argument("--only", nargs="+", help="Episode keys to replay")
    args = parser.parse_args()
    from agent.benchmark_runner import run_episode

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Use a fresh output directory for each run")
    selected = {key(e): e for e in EPISODES}
    if args.only and set(args.only) - selected.keys():
        parser.error("Unknown episode key")
    (out / "videos").mkdir(exist_ok=True, parents=True)
    for key_name, (suite, task, state) in selected.items():
        if args.only and key_name not in args.only:
            continue
        if not (args.source / "views" / key_name / "1.json").is_file():
            parser.error(f"Missing archived plan for {key_name}")
        print("START", key_name, flush=True)
        row = run_episode(
            suite=suite,
            task_id=task,
            init_state_idx=state,
            mode="async",
            provider=Replay(args.source / "views" / key_name, out / "views" / key_name, args.raw_ids),
            record_dir=out / "videos",
            max_planner_calls=4,
            max_usd=0.90,
            motion_programs=True,
            via_mcp=True,
            route_memory=out / "routes.sqlite",
        )
        (out / (key_name + ".json")).write_text(json.dumps(row, indent=2, default=str))
        print("END", key_name, row["success"], row["planner_calls"], flush=True)


if __name__ == "__main__":
    main()
