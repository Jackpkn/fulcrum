"""Run live visual programs per task through the in-process LIBERO MCP server."""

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
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--share-experience", action="store_true",
                        help="Share a single initially empty ratings store across sequential one-call replays")
    parser.add_argument("--freeze", type=int)
    parser.add_argument("--only", nargs="+", type=int)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Read previously saved programs for separate controller diagnostics",
    )
    args = parser.parse_args()
    if args.share_experience and not args.replay:
        parser.error("Use --share-experience with --replay")
    if args.adaptive and args.replay:
        parser.error("Use live decisions for adaptive episodes")
    if args.replay and args.freeze is not None:
        parser.error("Freeze and replay are separate operations")
    out = args.out.resolve()
    if args.share_experience and out.exists():
        parser.error("Shared-memory replay requires a new output directory")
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

    if args.replay:
        from ..regression.provider import Replay

        if out == args.replay.resolve():
            parser.error("Use a separate output directory")
        out.mkdir(exist_ok=True, parents=True)
        manifest = args.replay / "manifest.json"
    rows = json.loads(manifest.read_text())["rows"]
    shared = args.adaptive or args.share_experience
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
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
        if args.replay:
            provider = Replay(
                args.replay / f"{i:03d}" / "views", folder / "views", False
            )
            provider.retains_views = True
        else:
            provider = Interactive(folder / "views")
        result = run_episode(
            **task,
            mode="async",
            provider=provider,
            record_dir=out / "videos",
            max_planner_calls=4 if args.adaptive else 1,
            adaptive=args.adaptive,
            via_mcp=True,
            visual_events=True,
            motion_programs=True,
            route_memory=(out if shared else folder) / "routes.sqlite",
            record_stride=4,
        )
        result.update(
            adaptive=args.adaptive,
            replay=bool(args.replay),
            shared_experience=shared,
            controller_revision=revision,
            live_requests=0 if args.replay else result["planner_calls"],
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
