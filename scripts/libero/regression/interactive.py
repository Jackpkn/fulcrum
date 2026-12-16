"""Seeded live MCP panel. Read each .txt and its images, then atomically publish N.json."""

import argparse
import base64
import json
import time
from pathlib import Path

from .panel import EPISODES, key
from .protocol import seed_episode


class Interactive:
    name = "interactive-mcp"
    retains_views = True

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True)
        self.reset_session()

    def reset_session(self):
        self.n = 0
        self.last_usage = {"unmetered": True}

    def decide_tool_call(self, system, world, goal, images_b64):
        self.n += 1
        stem = self.directory / str(self.n)
        size = 0
        for label, encoded in images_b64:
            data = base64.b64decode(encoded)
            size += len(data)
            (self.directory / f"{self.n}_{label}.png").write_bytes(data)
        text = goal + "\n" + world["snapshot"]
        (self.directory / "system.md").write_text(system)
        stem.with_suffix(".txt").write_text(text)
        reply = stem.with_suffix(".json")
        print("AWAIT", stem, flush=True)
        until = time.monotonic() + 240
        while time.monotonic() < until:
            if reply.exists():
                data = reply.read_bytes()
                self.last_usage = dict(
                    unmetered=True,
                    images=len(images_b64),
                    image_bytes=size,
                    snapshot_bytes=len(text.encode()),
                    reply_bytes=len(data),
                )
                return json.loads(data)
            time.sleep(0.05)
        raise TimeoutError(str(reply))


def main():
    from agent.benchmark_runner import run_episode

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--layout-seed", type=int)
    parser.add_argument("--extra-only", action="store_true")
    args = parser.parse_args()
    episodes = list(EPISODES)
    if args.layout_seed is not None:
        import random

        rng = random.Random(args.layout_seed)
        extra = [
            (suite, task, rng.choice([i for i in range(50) if i != state]))
            for suite, task, state in rng.sample(EPISODES, 2)
        ]
        episodes = extra if args.extra_only else episodes + extra
    elif args.extra_only:
        parser.error("--extra-only requires --layout-seed")
    out = args.out.resolve()
    (out / "videos").mkdir(parents=True)
    for episode in episodes:
        suite, task, state = episode
        name = key(episode)
        seed = seed_episode(0, name)
        row = run_episode(
            suite=suite,
            task_id=task,
            init_state_idx=state,
            mode="async",
            provider=Interactive(out / "views" / name),
            record_dir=out / "videos",
            max_planner_calls=4,
            max_usd=0.90,
            motion_programs=True,
            via_mcp=True,
            route_memory=out / "routes.sqlite",
            visual_events=not args.baseline,
        )
        row["episode_seed"] = seed
        for field in ("input_tokens", "output_tokens", "total_tokens", "cost_usd"):
            row[field] = None
        (out / (name + ".json")).write_text(json.dumps(row, indent=2, default=str))
        print("END", name, row["success"], row["planner_calls"], flush=True)


if __name__ == "__main__":
    main()
