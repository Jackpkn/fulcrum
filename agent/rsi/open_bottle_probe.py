"""No-LLM physics probe for the `unscrew` skill on the primitive bottle (`open_bottle` YCB scene).

Each seed randomises the bottle's position on the table and the cap's seat angle. The probe perceives
the scene from depth only (the tallest cluster is the bottle), tags it, runs `unscrew`, and then grades
with the simulator's ground truth. Ground truth is used here for scoring only, never by the skill.

Usage (from the worktree root):
    PYTHONPATH=$PWD:<fulcrum>/third_party/LIBERO <fulcrum>/.venv/bin/python -m agent.rsi.open_bottle_probe --seeds 0-4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent.platforms.ycb_real_adapter import YcbRealAdapter


def _parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            out.extend(range(lo, hi + 1))
        elif part.strip():
            out.append(int(part))
    return out


def _bottle_cluster(world: dict[str, Any]) -> dict[str, Any]:
    """The bottle: the cluster standing on the table, taller than its footprint (depth only).

    The robot and the cap float above the table, so only an object resting on it has its base on the table.
    """
    table_z = float(world["table_z"])
    candidates = []
    for c in world["clusters"]:
        hx, hy, hz = (float(v) for v in c["half_extents"])
        bottom = float(c["centroid"][2]) - hz
        if abs(bottom - table_z) < 0.02 and hz > max(hx, hy):
            candidates.append(c)
    if not candidates:
        raise RuntimeError("no upright bottle-like cluster in the scene")
    return max(candidates, key=lambda c: float(c["half_extents"][2]))


def run_trial(seed: int, record_video_path: str | Path | None = None) -> dict[str, Any]:
    ad = YcbRealAdapter(task_name="open_bottle", seed=seed, fuse_wrist_depth=False, record_video_path=record_video_path)
    try:
        world = ad.observe_world()
        bottle = _bottle_cluster(world)
        ad.execute_skill("tag_object", {"cluster_id": bottle["cluster_id"], "label": "bottle"})
        out = ad.execute_skill("unscrew", {"label": "bottle"})
        grade = ad.grade_physics()
        fault = out.get("fault") or (out.get("report") or {}).get("fault")
        return {
            "seed": seed,
            "success": bool(grade["success"]),
            "fault": fault,
            "cycles": out.get("cycles"),
            "turns": out.get("turns"),
            "preload_n": out.get("preload_n"),
            "steps": ad.total_steps,
            "grade": grade,
        }
    finally:
        ad.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Unscrew probe on the primitive bottle (no LLM)")
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--video", default=None, help="record an MP4 of the first seed")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    results: list[dict[str, Any]] = []
    for i, seed in enumerate(_parse_seeds(args.seeds)):
        res = run_trial(seed, record_video_path=args.video if (i == 0 and args.video) else None)
        results.append(res)
        print(json.dumps({k: res[k] for k in ("seed", "success", "fault", "cycles", "turns", "preload_n", "steps")}), flush=True)
    n = len(results)
    wins = sum(r["success"] for r in results)
    print(f"success {wins}/{n}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
