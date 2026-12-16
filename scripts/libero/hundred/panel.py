"""Freeze paired task/layout identities before inspecting camera views."""

import json
import random
import re
from pathlib import Path

SUITES = {
    f"libero_{s}": 90 if s == "90" else 10
    for s in ("90", "10", "spatial", "goal", "object")
}
PATTERN = re.compile(
    r"(libero_(?:90|10|goal|object|spatial))_(?:task_?)?(\d+)_(?:seed)?(\d+)"
)


def history(roots):
    seen = set()

    def scan(row):
        if isinstance(row, list):
            for v in row:
                scan(v)
        elif isinstance(row, dict):
            suite = row.get("suite", row.get("suite_name"))
            if isinstance(suite, str) and suite in SUITES and "task_id" in row:
                seen.add(
                    (
                        suite,
                        int(row["task_id"]),
                        int(row.get("init_state_idx", row.get("seed", 0))),
                    )
                )
            for v in row.values():
                if isinstance(v, (dict, list)):
                    scan(v)

    for root in roots:
        for path in root.rglob("*"):
            for s, t, k in PATTERN.findall(path.name):
                seen.add((s, int(t), int(k)))
            if (
                path.suffix == ".json"
                and path.stat().st_size < 50_000_000
                and path.name not in ("trace.json", "metrics.json")
            ):
                try:
                    scan(json.loads(path.read_text()))
                except (ValueError, TypeError):
                    continue
    return seen


def select(seen, seed):
    rng = random.Random(seed)
    prior = {(s, t) for s, t, _ in seen}
    pool = [(s, i) for s, n in SUITES.items() for i in range(n)]
    rng.shuffle(pool)
    pool.sort(key=lambda x: x in prior)
    cases = []
    for s, i in pool[:100]:
        # Keep clear of legacy panels that used the first few layouts.
        choices = [k for k in range(10, 50) if (s, i, k) not in seen]
        cases.append(
            dict(
                suite=s,
                task_id=i,
                init_state_idx=rng.choice(choices),
                prior_task=(s, i) in prior,
            )
        )
    rng.shuffle(cases)
    return cases
