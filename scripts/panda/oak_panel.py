"""Freeze all randomized requests before running them. No replacement cases."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import argparse
import json
import time
from pathlib import Path
from agent.panda_lab.bottles import panel
from agent.panda_lab.oak import build_oak
from .oak_open import execute
from .oak_open_audit import grade


def run(case):
    out, bottle = case
    start = time.perf_counter()
    execute(out, bottle)
    wall = time.perf_counter() - start
    (out / "fixture.json").write_text(json.dumps(asdict(bottle)))
    model, _ = build_oak(threaded=True, bottle=bottle)
    stats = grade(out, model)
    log = json.loads((out / "log.json").read_text())
    probes = json.loads((out / "probes.json").read_text())
    result = dict(
        **asdict(bottle),
        **stats,
        controller=log["status"],
        probes=probes,
        contacts=log["contacts"],
        sim_s=len(log["samples"]) / 100,
        wall_s=round(wall, 3),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print("RESULT", out.name, bottle.kind, log["status"], stats["opened"], flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    args.root.mkdir(parents=True)
    scenes = list(panel(args.seed))
    (args.root / "manifest.json").write_text(
        json.dumps(dict(seed=args.seed, cases=[asdict(b) for b in scenes]), indent=2)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(
            pool.map(
                run, [(args.root / f"{i:02}", spec) for i, spec in enumerate(scenes, 1)]
            )
        )
    (args.root / "results.json").write_text(json.dumps(rows, indent=2))
