"""Compare complete runs, preserving every previously successful episode."""

import argparse
import json
from pathlib import Path

from .panel import EPISODES, key


def load_run(directory, *, include_audit=False):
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
        if include_audit:
            if row.get("contact_audited") is not True:
                raise ValueError(f"Missing contact audit in {path}")
            counts = row["unintended_contact_count"], row["fault_interrupts"]
            if any(type(value) is not int or value < 0 for value in counts):
                raise ValueError(f"Invalid audit counts in {path}")
            scores[name] = counts
        else:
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


def audit_increases(before, after):
    """A task may still succeed after an extra collision or interrupted attempt."""
    protocol, old = load_run(before, include_audit=True)
    current, new = load_run(after, include_audit=True)
    if protocol != current:
        raise ValueError("Cannot compare different control protocols")
    return {
        name: (old[name], new[name])
        for name in old
        if any(b > a for a, b in zip(old[name], new[name]))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--audit", action="store_true", help="Also gate contact flags and fault interrupts")
    args = parser.parse_args()
    try:
        lost, gained = compare(args.baseline, args.candidate)
        increases = audit_increases(args.baseline, args.candidate) if args.audit else {}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print("Lost", lost, "Gained", gained)
    if args.audit:
        print("Increased (contacts, faults)", increases)
    return int(bool(lost or increases))


if __name__ == "__main__":
    raise SystemExit(main())
