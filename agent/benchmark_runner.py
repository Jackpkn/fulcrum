"""Autonomous Frozen-VLM Benchmark Runner (Sync vs. Async) on Official LIBERO Suites.

Evaluates Fulcrum's `EventDrivenAsyncOrchestrator` + `LiberoAdapter` + pure RGB-D C11/NEON
perception end-to-end with ZERO human intervention on unseen initial states (`init_state_idx`),
measuring official `env.check_success()`, wall-clock time, planner calls, and exact API tokens.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

from agent.async_orchestrator import EventDrivenAsyncOrchestrator
from agent.platforms.libero_adapter import LiberoAdapter
from agent.providers import VLMProvider, create_provider, load_env_file

SYSTEM_PROMPT = """You are a stateless vision-language robot planner driving a 7-DoF Franka Panda arm via Fulcrum's verified manipulation harness.

You receive:
1. Two live camera images: `agentview` (with numbered Set-of-Mark badges [1], [2]... and pixel ruler ticks 64..320) and `wrist_cam`.
2. A compact stateless world snapshot (TABLE_Z, EE pose, GRIPPER state, TRACKED OBJECTS, UNTAGGED 3D CLUSTERS, CONTAINMENT predicates, and RECENT REPORTS).

Respond ONLY with strict valid JSON matching this schema:
{
  "tags": [
    {"cluster_id": 2, "label": "alphabet_soup", "is_container": false}
  ],
  "plan": [
    {"skill": "carry", "args": {"label": "alphabet_soup", "target_label": "basket"}},
    {"skill": "carry", "args": {"label": "tomato_sauce", "target_label": "basket"}}
  ],
  "preempt": false,
  "done": false
}

Available verified skills in `plan`:
- `carry`: {"label": "<src>", "target_label": "<dst>"} OR {"label": "<src>", "target_xyz": [x, y, z]}
  - Wide containers (bowls/baskets wider than 8 cm) automatically trigger obstacle-free rim-grasp + lever-arm placement compensation when tagged with `"is_container": true`.
  - Optional args: `"approach_dir": [dx, dy, dz]` (horizontal entry for microwaves/shelves), `"pick_yaw_rad": "auto"`, `"grasp_z_offset": float`.
- `insert`: same args as `carry`, drops gently inside a receptacle/container.
- `push`: {"label": "<obj>", "target_xyz": [x, y, z]} OR {"start_xyz": [x, y, z], "target_xyz": [x, y, z], "behind_m": 0.05}.
- `press`: {"label": "<obj>", "axis": [0, 0, -1], "depth_m": 0.025} OR {"start_xyz": [x, y, z], "axis": [0, 0, -1]}.
- `twist`: {"label": "<knob>", "angle_rad": 1.57} OR {"start_xyz": [x, y, z], "angle_rad": 1.57}.
- `pull_articulated`: {"handle_label": "<handle>", "pull_axis_hint": [dx, dy, dz], "distance_m": 0.14}.

Rules:
1. On Turn 0, inspect the numbered [1], [2]... badges on `agentview` and include ALL relevant task objects in `tags`, AND emit the FULL ordered multi-step `plan` so the arm can execute continuously without pausing.
2. Mark baskets, bowls, plates, pots, caddies, and trays with `"is_container": true`.
3. Never repeat an operation already confirmed in CONTAINMENT or RECENT REPORTS (e.g., if soup is already INSIDE basket, only plan remaining subgoals).
4. Set `"done": true` ONLY when every part of the task goal is verified complete and GRIPPER is EMPTY.
"""


def run_episode(
    *,
    suite: str,
    task_id: int,
    init_state_idx: int,
    mode: str,
    provider: VLMProvider,
    max_planner_calls: int = 6,
    max_ops: int = 8,
    record_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one fully autonomous VLM episode on `(suite, task_id, init_state_idx)`."""
    rec_path = (
        record_dir / f"{suite}_task_{task_id}_seed{init_state_idx}_{mode}.mp4"
        if record_dir is not None
        else None
    )
    adapter = LiberoAdapter(
        suite_name=suite,
        task_id=task_id,
        init_state_idx=init_state_idx,
        record_path=rec_path,
        live_preview_path=None,
    )
    usage_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    vlm_wall_s = 0.0

    def enrich_with_images(world: dict[str, Any]) -> dict[str, Any]:
        # Called strictly on the main thread (OpenGL-safe) right before waking planner!
        ov_b64, wr_b64, proj = adapter.render_som_views_b64()
        out = dict(world)
        out["clusters"] = proj
        out["_images_b64"] = [("agentview_som", ov_b64), ("wrist_cam", wr_b64)]
        return out

    def planner_fn(prompt_text: str, snap_world: dict[str, Any]) -> dict[str, Any]:
        nonlocal vlm_wall_s
        imgs = snap_world.get("_images_b64") or []
        t_v0 = time.monotonic()
        reply = provider.decide_tool_call(
            SYSTEM_PROMPT,
            {"snapshot": prompt_text},
            adapter.task_language,
            images_b64=imgs,
        )
        vlm_wall_s += time.monotonic() - t_v0
        for k in usage_totals:
            usage_totals[k] += int(provider.last_usage.get(k, 0))
        return reply if isinstance(reply, dict) else {}

    try:
        orch = EventDrivenAsyncOrchestrator(
            adapter,
            planner_fn,
            adapter.task_language,
            mode=mode,
            max_planner_calls=max_planner_calls,
            max_ops=max_ops,
            snapshot_enricher=enrich_with_images,
        )
        res = orch.run()
        vid_info = adapter.save_video()
        return {
            "suite": suite,
            "task_id": task_id,
            "task_language": adapter.task_language,
            "init_state_idx": init_state_idx,
            "mode": mode,
            "model": provider.name,
            "success": bool(res["success"]),
            "wall_s": float(res["wall_s"]),
            "vlm_wall_s": round(vlm_wall_s, 2),
            "sim_steps": int(adapter.total_steps),
            "planner_calls": int(res["planner_calls"]),
            "ops_executed": int(res["ops_executed"]),
            "reconciled_plans": int(res["reconciled_plans"]),
            "fault_interrupts": int(res["fault_interrupts"]),
            "input_tokens": usage_totals["input_tokens"],
            "output_tokens": usage_totals["output_tokens"],
            "total_tokens": usage_totals["total_tokens"],
            "video_path": str(vid_info.get("path", "")) if vid_info.get("exists") else "",
            "reports": res.get("reports", []),
        }
    finally:
        adapter.close()


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    summary: dict[str, Any] = {}
    for mode, items in by_mode.items():
        n = max(1, len(items))
        wins = sum(1 for x in items if x["success"])
        summary[mode] = {
            "episodes": len(items),
            "successes": wins,
            "success_rate_pct": round(100.0 * wins / n, 1),
            "mean_wall_s": round(sum(x["wall_s"] for x in items) / n, 2),
            "mean_vlm_wall_s": round(sum(x["vlm_wall_s"] for x in items) / n, 2),
            "mean_planner_calls": round(sum(x["planner_calls"] for x in items) / n, 2),
            "mean_total_tokens": round(sum(x["total_tokens"] for x in items) / n, 1),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Fulcrum Autonomous Frozen-VLM Benchmark (Sync vs Async)")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--tasks", default="0,1,2,4,5", help="Comma-separated LIBERO task IDs")
    parser.add_argument("--init-state", type=int, default=1, help="Unseen LIBERO init_state_idx")
    parser.add_argument("--modes", default="sync,async", help="Comma-separated modes: sync,async")
    parser.add_argument("--backend", default="gemini", help="openai|anthropic|gemini")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--env-file", default="~/.tori/.env", help="Optional .env file for API keys")
    parser.add_argument("--out-dir", default="benchmarks", help="Directory for CSV + JSON results")
    parser.add_argument("--record-videos", action="store_true", help="Also save 1.0x MP4 per episode")
    args = parser.parse_args()

    load_env_file(args.env_file)
    load_env_file(".env")
    provider = create_provider(args.backend, model=args.model)

    task_ids = [int(t.strip()) for t in args.tasks.split(",") if t.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = out_dir / "videos" if args.record_videos else None

    csv_path = out_dir / f"{args.suite}_seed{args.init_state}_sync_vs_async.csv"
    json_path = out_dir / f"{args.suite}_seed{args.init_state}_sync_vs_async.json"
    fields = [
        "suite",
        "task_id",
        "task_language",
        "init_state_idx",
        "mode",
        "model",
        "success",
        "wall_s",
        "vlm_wall_s",
        "sim_steps",
        "planner_calls",
        "ops_executed",
        "reconciled_plans",
        "fault_interrupts",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "video_path",
    ]

    def _flush() -> dict[str, Any]:
        summary = _summarize(rows)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        json_path.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8")
        return summary

    rows: list[dict[str, Any]] = []
    for tid in task_ids:
        for mode in modes:
            print(f"[BENCH] suite={args.suite} task={tid} seed={args.init_state} mode={mode} model={provider.name} ...", flush=True)
            row = run_episode(
                suite=args.suite,
                task_id=tid,
                init_state_idx=args.init_state,
                mode=mode,
                provider=provider,
                record_dir=rec_dir,
            )
            rows.append(row)
            _flush()
            status = "PASS" if row["success"] else "FAIL"
            print(
                f"  -> {status} | wall={row['wall_s']}s (vlm={row['vlm_wall_s']}s) | "
                f"calls={row['planner_calls']} | ops={row['ops_executed']} | tokens={row['total_tokens']}",
                flush=True,
            )
            time.sleep(2.5)

    summary = _flush()
    print(f"\n[SUMMARY] {json.dumps(summary, indent=2)}")
    print(f"[SAVED] {csv_path} & {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
