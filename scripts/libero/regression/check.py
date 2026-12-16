"""Compare complete runs, preserving every previously successful episode."""

import argparse
import json
from pathlib import Path

from .panel import EPISODES, key


def load_run(directory):
    scores = {}
    protocol = None
    for episode in EPISODES:
        name = key(episode)
        path = directory / f"{name}.json"
        row = json.loads(path.read_text())
        identity = row["suite"], row["task_id"], row["init_state_idx"]
        if identity != episode or type(row["success"]) is not bool:
            raise ValueError(f"Invalid identity or outcome in {path}")
        current = row["model"], row["mode"], row["via_mcp"], row.get("replay_protocol")
        if protocol is not None and protocol != current:
            raise ValueError(f"Mixed protocols in {directory}")
        protocol = current
        scores[name] = row["success"]
    return protocol, scores


def compare(before, after):
    protocol, old = load_run(before)
    current, new = load_run(after)
    if current != protocol:
        raise ValueError(f"Incompatible protocols {protocol} and {current}")
    lost = [name for name in old if old[name] and not new[name]]
    gained = [name for name in old if new[name] and not old[name]]
    return lost, gained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        lost, gained = compare(args.baseline, args.candidate)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print("Lost", lost, "Gained", gained)
    return int(bool(lost))


if __name__ == "__main__":
    raise SystemExit(main())
