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

import numpy as np

from agent.platforms.two_arm_grasp import HOLD_KP, hold_with_reachable_arm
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


def run_trial_two_arm(seed: int, record_video_path: str | Path | None = None) -> dict[str, Any]:
    """One arm side-grasps and holds the bottle body (the one on the far side from where the cap goes, if it
    reaches); the other unscrews the cap and places it on the table."""
    ad = YcbRealAdapter(
        task_name="open_bottle", seed=seed, fuse_wrist_depth=False, record_video_path=record_video_path, two_arm=True
    )
    try:
        bottle = _bottle_cluster(ad.observe_world())
        ad.execute_skill("tag_object", {"cluster_id": bottle["cluster_id"], "label": "bottle"})
        start_xyz, start_rot = ad._body_state("bottle")[0], ad._body_state("bottle")[1]
        # The unscrew sets the cap down on the bottle's +y side: the arm based there turns it.
        held, _, turn_arm = hold_with_reachable_arm(ad, "bottle", work_side_y=1.0)
        if not held.get("ok"):
            return _two_arm_result(seed, ad, held, start_xyz, start_rot, None)
        ad.select_arm(turn_arm)
        # The unscrewing hand is stiff while it twists: the thread's reaction otherwise drags it sideways.
        ad.set_driven_stiffness(HOLD_KP)
        out = ad.execute_skill("unscrew", {"label": "bottle", "body_held": True})
        return _two_arm_result(seed, ad, held, start_xyz, start_rot, out)
    finally:
        ad.close()


def _two_arm_result(
    seed: int,
    ad: YcbRealAdapter,
    held: dict[str, Any],
    start_xyz: np.ndarray,
    start_rot: np.ndarray,
    out: dict[str, Any] | None,
) -> dict[str, Any]:
    """Grade with ground truth (never used by skills): cap off and placed, and the bottle body's drift and tilt."""
    grade = ad.grade_physics()
    end_xyz, end_rot = ad._body_state("bottle")[0], ad._body_state("bottle")[1]
    drift_m = float(np.linalg.norm(np.asarray(end_xyz)[:2] - np.asarray(start_xyz)[:2]))
    tilt_deg = float(np.degrees(np.arccos(np.clip(float(end_rot[2, 2]), -1.0, 1.0))))
    fault = (out or {}).get("fault") or ((out or {}).get("report") or {}).get("fault") or held.get("fault")
    return {
        "seed": seed,
        "success": bool(grade["success"]) if out is not None else False,
        "fault": fault,
        "cycles": (out or {}).get("cycles"),
        "turns": (out or {}).get("turns"),
        "steps": ad.total_steps,
        "bottle_drift_m": round(drift_m, 4),
        "bottle_tilt_deg": round(tilt_deg, 2),
        "grade": grade,
        "_start_tilt_deg": round(float(np.degrees(np.arccos(np.clip(float(start_rot[2, 2]), -1.0, 1.0)))), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Unscrew probe on the primitive bottle (no LLM)")
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--video", default=None, help="record an MP4 of the first seed")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--two-arm", action="store_true", help="the nearer arm holds the bottle, the other unscrews")
    args = parser.parse_args()
    results: list[dict[str, Any]] = []
    for i, seed in enumerate(_parse_seeds(args.seeds)):
        video = args.video if (i == 0 and args.video) else None
        res = run_trial_two_arm(seed, record_video_path=video) if args.two_arm else run_trial(seed, record_video_path=video)
        results.append(res)
        print(json.dumps({k: res.get(k) for k in ("seed", "success", "fault", "cycles", "turns", "preload_n", "steps", "bottle_drift_m", "bottle_tilt_deg")}, default=str), flush=True)
    n = len(results)
    wins = sum(r["success"] for r in results)
    print(f"success {wins}/{n}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
