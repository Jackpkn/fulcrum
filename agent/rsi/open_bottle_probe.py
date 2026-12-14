"""No-LLM physics probe for the `unscrew` and `screw_on` skills on the primitive bottle (YCB scenes
`open_bottle`, `close_bottle`, `open_close_bottle`).

Each seed randomises the bottle's position on the table and the cap's seat angle. The probe perceives
the scene from depth only (the tallest cluster is the bottle), tags it, runs `unscrew`, and then grades
with the simulator's ground truth. Ground truth is used here for scoring only, never by the skill.

Usage (from the worktree root):
    PYTHONPATH=$PWD:<fulcrum>/third_party/LIBERO <fulcrum>/.venv/bin/python -m agent.rsi.open_bottle_probe --seeds 0-4
    ... --two-arm | --close | --open-close
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agent.platforms.two_arm_grasp import HOLD_KP, hold_with_reachable_arm
from agent.platforms.ycb_real_adapter import YcbRealAdapter

# A cluster resting on the table has its fitted base this close to the table plane (depth noise and the
# voxel size of the clustering put it within about two voxels).
RESTING_TOL_M = 0.02


def _parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            out.extend(range(lo, hi + 1))
        elif part.strip():
            out.append(int(part))
    return out


def _resting(world: dict[str, Any], c: dict[str, Any]) -> bool:
    """The cluster's base is on the table (within the table-fit tolerance the cluster bottoms carry)."""
    return abs(float(c["centroid"][2]) - float(c["half_extents"][2]) - float(world["table_z"])) < RESTING_TOL_M


def _bottle_cluster(world: dict[str, Any]) -> dict[str, Any]:
    """The bottle: the cluster standing on the table, taller than its footprint (depth only).

    The robot and the cap float above the table, so only an object resting on it has its base on the table.
    """
    candidates = []
    for c in world["clusters"]:
        hx, hy, hz = (float(v) for v in c["half_extents"])
        if _resting(world, c) and hz > max(hx, hy):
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


def _cap_cluster(world: dict[str, Any], bottle_xy: np.ndarray) -> dict[str, Any]:
    """The cap: the cluster resting on the table nearest the bottle, other than the bottle itself (depth only)."""
    candidates = [c for c in world["clusters"] if _resting(world, c) and not _is_bottle(c, bottle_xy)]
    if not candidates:
        raise RuntimeError("no cap-like cluster on the table")
    return min(candidates, key=lambda c: float(np.linalg.norm(np.asarray(c["centroid"][:2], dtype=np.float64) - bottle_xy)))


def _is_bottle(c: dict[str, Any], bottle_xy: np.ndarray) -> bool:
    hx, hy = (float(v) for v in c["half_extents"][:2])
    return float(np.linalg.norm(np.asarray(c["centroid"][:2], dtype=np.float64) - bottle_xy)) < max(hx, hy)


def run_trial_close(seed: int, record_video_path: str | Path | None = None, open_first: bool = False) -> dict[str, Any]:
    """Close the bottle (cap starts on the table) or, with `open_first`, unscrew it and close it again in one
    episode. One arm holds the body; the other carries and turns the cap."""
    task = "open_close_bottle" if open_first else "close_bottle"
    ad = YcbRealAdapter(task_name=task, seed=seed, fuse_wrist_depth=False, record_video_path=record_video_path, two_arm=True)
    try:
        bottle = _bottle_cluster(ad.observe_world())
        bottle_xy = np.asarray(bottle["centroid"][:2], dtype=np.float64)
        ad.execute_skill("tag_object", {"cluster_id": bottle["cluster_id"], "label": "bottle"})
        start_xyz, start_rot = ad._body_state("bottle")[0], ad._body_state("bottle")[1]
        held: dict[str, Any] = {"ok": True}
        if open_first:
            opened = ad.execute_skill("unscrew", {"label": "bottle"})
            if not opened.get("ok"):
                return {**_two_arm_result(seed, ad, held, start_xyz, start_rot, opened), "stage": "unscrew"}
        cap = _cap_cluster(ad.observe_world(), bottle_xy)
        ad.execute_skill("tag_object", {"cluster_id": cap["cluster_id"], "label": "cap"})
        out = ad.execute_skill("screw_on", {"label": "bottle", "cap_label": "cap"})
        return {**_two_arm_result(seed, ad, held, start_xyz, start_rot, out), "click_drop_m": out.get("click_drop_m"), "pitch_m": out.get("pitch_m")}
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
    parser.add_argument("--close", action="store_true", help="screw the cap lying on the table onto the bottle")
    parser.add_argument("--open-close", action="store_true", help="unscrew, then screw the cap back on, one episode")
    args = parser.parse_args()
    results: list[dict[str, Any]] = []
    for i, seed in enumerate(_parse_seeds(args.seeds)):
        video = args.video if (i == 0 and args.video) else None
        if args.close or args.open_close:
            res = run_trial_close(seed, record_video_path=video, open_first=args.open_close)
        elif args.two_arm:
            res = run_trial_two_arm(seed, record_video_path=video)
        else:
            res = run_trial(seed, record_video_path=video)
        results.append(res)
        print(json.dumps({k: res.get(k) for k in ("seed", "success", "stage", "fault", "cycles", "turns", "click_drop_m", "pitch_m", "steps", "bottle_drift_m", "bottle_tilt_deg")}, default=str), flush=True)
    n = len(results)
    wins = sum(r["success"] for r in results)
    print(f"success {wins}/{n}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
