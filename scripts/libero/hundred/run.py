"""Run one live visual program per task through the in-process LIBERO MCP server."""

import argparse
import json
import subprocess
from pathlib import Path
from .panel import history, select
from ..regression.interactive import Interactive
from ..regression.panel import key
from ..regression.protocol import seed_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--freeze", type=int)
    parser.add_argument("--only", nargs="+", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    manifest = out / "manifest.json"
    if args.freeze is not None:
        seen = history(
            [
                Path("benchmarks"),
                Path("videos"),
                Path("scripts/libero/regression/fixtures"),
            ]
        )
        rows = select(seen, args.freeze)
        out.mkdir(parents=True, exist_ok=False)
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        manifest.write_text(
            json.dumps(dict(seed=args.freeze, revision=rev, rows=rows), indent=2)
        )
        print(
            len(seen),
            "previous layouts;",
            sum(r["prior_task"] for r in rows),
            "previous task IDs",
        )
        return
    from agent.benchmark_runner import run_episode

    rows = json.loads(manifest.read_text())["rows"]
    (out / "videos").mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        if args.only and i not in args.only:
            continue
        folder = out / f"{i:03d}"
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        task = {k: v for k, v in row.items() if k != "prior_task"}
        name = key((row["suite"], row["task_id"], row["init_state_idx"]))
        seed = seed_episode(0, name)
        print("START", i, name, flush=True)
        result = run_episode(
            **task,
            mode="async",
            provider=Interactive(folder / "views"),
            record_dir=out / "videos",
            max_planner_calls=1,
            via_mcp=True,
            visual_events=True,
            motion_programs=True,
            route_memory=folder / "routes.sqlite",
            record_stride=4,
        )
        result.update(
            episode_seed=seed,
            prior_task=row["prior_task"],
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            cost_usd=None,
        )
        (folder / "result.json").write_text(json.dumps(result, indent=2, default=str))
        print("END", i, result["success"], flush=True)


if __name__ == "__main__":
    main()
