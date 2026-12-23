"""Autonomous Frozen-VLM Benchmark Runner (Sync vs. Async) on Official LIBERO Suites.

Evaluates Fulcrum's `EventDrivenAsyncOrchestrator` + `LiberoAdapter` + pure RGB-D C11/NEON
perception end-to-end with ZERO human intervention on unseen initial states (`init_state_idx`),
measuring official `env.check_success()`, wall-clock time, planner calls, and exact API tokens.

Each task runs over several init states; per-task and aggregate success rates are reported with
Wilson score intervals at an explicit confidence level, plus unplanned-contact safety metrics
from the per-step contact auditor whenever one is attached to the adapter.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
import time
from typing import Any

from agent.async_orchestrator import EventDrivenAsyncOrchestrator
from agent.benchmark_stats import SUMMARY_CSV_FIELDS, summarize_episodes, summary_csv_rows
from agent.parallel_libero import McpLiberoAdapter, run_jobs_parallel
from agent.platforms.env_perturbation import parse_perturbation
from agent.platforms.libero_adapter import LiberoAdapter
from agent.providers import VLMProvider, create_provider, load_env_file

SYSTEM_PROMPT = """You are a stateless vision-language robot planner driving a 7-DoF Franka Panda arm via Fulcrum's verified manipulation harness.

You receive:
1. Two live camera images: `agentview` (with numbered Set-of-Mark badges [1], [2]... and pixel ruler ticks 64..320) and `wrist_cam`.
2. A compact stateless world snapshot (TABLE_Z, EE pose, GRIPPER state, TRACKED OBJECTS, UNTAGGED 3D CLUSTERS, CONTAINMENT predicates, GOAL LEDGER, BUDGET, and RECENT REPORTS).

Respond ONLY with strict valid JSON matching this schema:
{
  "tags": [
    {"cluster_id": 2, "label": "alphabet_soup", "is_container": false}
  ],
  "plan": [
    {"skill": "carry", "args": {"label": "alphabet_soup", "target_label": "basket"}},
    {"skill": "carry", "args": {"label": "tomato_sauce", "target_label": "basket"}}
  ],
  "goal": [
    {"subject": "alphabet_soup", "relation": "INSIDE", "target": "basket"},
    {"subject": "tomato_sauce", "relation": "INSIDE", "target": "basket"}
  ],
  "preempt": false,
  "done": false
}

 Note on `tags`: prefer `{"cluster_id": <id>, "label": "<name>", "is_container": bool}`; if a required object or specific sub-part/compartment (e.g. `"back_compartment"` of a caddy) has no separate badge, pass `{"box_uv": [u0, v0, u1, v1], "label": "<name>", "is_container": bool}` using `agentview` ruler coordinates (0..384) to segment its 3D OBB directly from depth.

Available verified skills in `plan`:
- `carry`: {"label": "<src>", "target_label": "<dst>"} OR {"label": "<src>", "target_label": "<anchor>", "relation": "right_of|left_of|in_front_of|behind"} OR {"label": "<src>", "target_xyz": [x, y, z]}
  - Wide containers (bowls/baskets wider than 8 cm) automatically trigger obstacle-free rim-grasp + lever-arm placement compensation when tagged with `"is_container": true`.
  - When placing relative to another object (e.g. "to the right of the plate"), use `"relation": "right_of"` with `"target_label": "plate"` instead of guessing raw coordinates.
  - Optional args: `"approach_dir": [dx, dy, dz]` (horizontal entry for microwaves/shelves/drawers), `"pick_yaw_rad": "auto"`, `"grasp_z_offset": float`.
- `insert`: same args as `carry`, gently places inside a receptacle/drawer/microwave/compartment (pass `"approach_dir"` when entering from the front of a cabinet or microwave).
- `push`: {"label": "<obj>", "target_xyz": [x, y, z], "approach_dir": [dx, dy, dz]} (pass `"label"` + push destination + `"approach_dir"` pointing inward when closing doors or drawers).
- `press`: {"label": "<obj>", "axis": [0, 0, -1], "depth_m": 0.025} OR {"start_xyz": [x, y, z], "axis": [0, 0, -1]}.
- `twist`: {"label": "<knob>", "angle_rad": 1.57} OR {"start_xyz": [x, y, z], "angle_rad": 1.57}.
- `pull_articulated`: {"handle_label": "<handle>", "pull_axis_hint": [dx, dy, dz], "distance_m": 0.14}.
- `unscrew`: {"label": "<bottle>"} grips the cap, turns it until it comes off the thread, and sets it on the table to the left (+y) of the bottle (with two arms, the other arm holds the bottle). Tag the whole bottle, not the cap.

Rules:
1. On Turn 0, inspect the numbered [1], [2]... badges on `agentview` and include ONLY task-relevant objects in `tags`, AND emit the FULL ordered multi-step `plan` so the arm can execute continuously without pausing.
2. On later turns, return `"tags": []` unless a required object is missing (`TrackingLost`) or a prior tag was confirmed wrong after a fault — NEVER blindly re-tag objects already listed in `TRACKED OBJECTS`.
3. Mark baskets, bowls, plates, pots, caddies, and trays with `"is_container": true`.
4. Never repeat an operation already confirmed in CONTAINMENT or RECENT REPORTS (e.g., if soup is already INSIDE basket, only plan remaining subgoals).
5. Prefer named `target_label` placements over guessed raw `target_xyz`; if you must supply `target_xyz`, keep `z` near `TABLE_Z` + object height (never above `TABLE_Z + 0.35m`).
6. Set `"done": true` ONLY when every part of the task goal is verified complete and GRIPPER is EMPTY.
7. On Turn 0 emit `goal`: every final relation the task requires, as {"subject", "relation", "target"} with relation one of INSIDE, ON, right_of, left_of, in_front_of, behind, or STATE (for things perception cannot see, e.g. a stove turned on: target = the state). The harness verifies the GOAL LEDGER from perception, refuses `done` while any `[ ]` remains, and skips ops that would move an object whose goal is already `[x]`.
8. A tracked label always names the same physical object; to re-tag a label onto a different object, the label's last operation must have FAULTED.
9. Read BUDGET before planning: when little remains, plan only the unmet ledger items.
"""


PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "integer"},
                    "box_uv": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    "label": {"type": "string"},
                    "is_container": {"type": "boolean"},
                },
                "required": ["label"],
            },
        },
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": ["carry", "insert", "push", "press", "twist", "pull_articulated", "unscrew"]},
                    "args": {"type": "object"},
                },
                "required": ["skill", "args"],
            },
        },
        "goal": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "relation": {
                        "type": "string",
                        "enum": ["INSIDE", "ON", "right_of", "left_of", "in_front_of", "behind", "STATE"],
                    },
                    "target": {"type": "string"},
                },
                "required": ["subject", "relation", "target"],
            },
        },
        "preempt": {"type": "boolean"},
        "done": {"type": "boolean"},
    },
    "required": ["tags", "plan", "done"],
}


WATCH_FRAME_PATH = Path("/tmp/fulcrum_libero_live.jpg")  # the frame `agent.live_preview` displays


def _episode_errored(row: dict[str, Any]) -> bool:
    """True if the episode raised before running (see parallel_libero's worker error row)."""
    return any(str(r).startswith("episode_error:") for r in (row.get("reports") or []))


def task_key(raw: Any) -> int | str:
    """LIBERO tasks are integer ids; YCB scene tasks are names (e.g. `fruit_to_bowl`)."""
    text = str(raw).strip()
    return int(text) if text.lstrip("-").isdigit() else text


def run_episode(
    *,
    suite: str,
    task_id: int | str,
    init_state_idx: int,
    mode: str,
    provider: VLMProvider,
    max_planner_calls: int = 8,
    max_ops: int = 10,
    max_wall_s: float = 300.0,
    record_dir: Path | None = None,
    pose_tolerance_m: float | None = None,
    via_mcp: bool = False,
    max_usd: float = 4.0,
    live_preview_path: Path | None = None,
    perturb: str | None = None,
    motion_programs: bool = False,
    route_memory: Path | None = None,
    visual_events: bool = False,
    adaptive: bool = False,
    record_stride: int = 1,
) -> dict[str, Any]:
    """Run one fully autonomous VLM episode on `(suite, task_id, init_state_idx)`.

    `perturb` (`kind:level`) changes only the simulated environment after reset; the harness never reads it.
    """
    rec_path = (
        record_dir / f"{suite}_task_{task_id}_seed{init_state_idx}_{mode}.mp4"
        if record_dir is not None
        else None
    )
    if motion_programs and (not suite.startswith(("libero_", "ycb")) or (via_mcp and not suite.startswith("libero_"))):
        raise ValueError("Motion proposals require the instrumented simulator adapter")
    provider.reset_session()
    adapter: Any
    if suite.startswith("ycb"):
        from agent.platforms.ycb_real_adapter import SCENE_TASKS, YcbRealAdapter

        scene = SCENE_TASKS.get(str(task_id))
        adapter = YcbRealAdapter(
            task_name=str(task_id),
            seed=init_state_idx,
            record_video_path=rec_path,
            live_preview_path=live_preview_path,
            two_arm=bool(scene and scene.two_arm),
        )
    elif suite == "robocasa":
        from agent.platforms.robocasa_adapter import RoboCasaAdapter

        adapter = RoboCasaAdapter(
            task_name=str(task_id), seed=init_state_idx, record_video_path=rec_path, live_preview_path=live_preview_path
        )
    elif via_mcp:
        adapter = McpLiberoAdapter(
            suite_name=suite,
            task_id=task_id,
            init_state_idx=init_state_idx,
            record_path=rec_path,
            record_stride=record_stride,
        )
    else:
        adapter = LiberoAdapter(
            suite_name=suite,
            task_id=task_id,
            init_state_idx=init_state_idx,
            record_path=rec_path,
            live_preview_path=live_preview_path,
            perturb=perturb,
        )
    session = None
    call_log = []
    prompt = SYSTEM_PROMPT
    if motion_programs:
        from agent.motion_program import MotionSession, GUIDE, validate
        session = adapter.enable_motion(route_memory) if via_mcp else MotionSession(adapter, route_memory)
        prompt += GUIDE

    usage_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    vlm_wall_s = 0.0
    cost_usd = 0.0
    budget_exhausted = False

    lookahead = None
    if adaptive:
        from agent.motion.lookahead import Lookahead
        if not visual_events or mode != "async":
            raise ValueError("Adaptive reasoning requires async visual events")
        lookahead = Lookahead()
    visual = None
    if visual_events:
        from agent.motion.visual import VisualEvents
        if not session or not getattr(provider, "retains_views", False):
            raise ValueError("Visual events require motion programs and a stateful planner")
        visual = VisualEvents(session)

    def enrich_with_images(world: dict[str, Any]) -> dict[str, Any]:
        # Called strictly on the main thread (OpenGL-safe) right before waking planner!
        if via_mcp:
            ov_b64, wr_b64, meta = adapter.capture_mcp_views_and_world()
            proj = meta.get("clusters", [])
        else:
            ov_b64, wr_b64, proj = adapter.render_som_views_b64()
        out = dict(world)
        out["clusters"] = proj
        out["_images_b64"] = [("agentview_som", ov_b64), ("wrist_cam", wr_b64)]
        if session and not visual:
            session.refresh()
        if session and session.preview:
            out["_images_b64"].append(("route_preview", session.preview))
        return out

    def planner_fn(prompt_text: str, snap_world: dict[str, Any]) -> dict[str, Any]:
        nonlocal vlm_wall_s, cost_usd, budget_exhausted
        if cost_usd >= max_usd or (session and max_usd-cost_usd < .10):
            budget_exhausted = True
            return {"tags": [], "plan": [], "done": True}
        if visual:
            prompt_text = visual.describe(prompt_text, snap_world)
        imgs = snap_world.get("_images_b64") or []
        t_v0 = time.monotonic()
        try:
            reply = provider.decide_tool_call(
                prompt,
                {"snapshot": prompt_text},
                adapter.task_language,
                images_b64=imgs,
            )
        except RuntimeError as exc:
            if not session or "HTTP 429" not in str(exc):
                raise
            duration=time.monotonic()-t_v0
            vlm_wall_s+=duration
            call_log.append(dict(error="HTTP 429",wall_s=round(duration,3)))
            return {"rejection":"ProviderRateLimited","stop":True}
        vlm_wall_s += time.monotonic() - t_v0
        for k in usage_totals:
            usage_totals[k] += int(provider.last_usage.get(k, 0))
        cost_usd += float(provider.last_usage.get("cost_usd", 0.0))
        if session:
            call_log.append(dict(provider.last_usage, wall_s=round(time.monotonic()-t_v0,3)))
            try:
                from agent.motion.schema import confirm_bindings
                return confirm_bindings(validate(reply, session.size), snap_world, session.size)
            except (KeyError, ValueError, TypeError) as exc:
                return {"rejection":str(exc)[:125]}
        return reply if isinstance(reply, dict) else {}

    try:
        orch = EventDrivenAsyncOrchestrator(
            adapter,
            planner_fn,
            adapter.task_language,
            mode=mode,
            max_planner_calls=max_planner_calls,
            max_ops=max_ops,
            max_wall_s=max_wall_s,
            snapshot_enricher=visual.observe if visual else enrich_with_images,
            planner_view=(lambda w: visual.prepare(w, enrich_with_images)) if visual else None,
            speculate=visual.speculate if visual and not adaptive else None,
            lookahead=lookahead,
            operation_executor=session.execute if session and not via_mcp else None,
            pose_tolerance_m=pose_tolerance_m,
            budget_note=lambda: f"usd_left={max(0.0, max_usd - cost_usd):.2f}",
        )
        res = orch.run()
        vid_info = adapter.save_video()
        auditor = adapter.contact_auditor
        return {
            **({"lookahead": lookahead.events} if lookahead else {}),
            **({"visual_events": visual.events} if visual else {}),
            "suite": suite,
            "task_id": task_id,
            "task_language": adapter.task_language,
            "init_state_idx": init_state_idx,
            "mode": mode,
            "model": provider.name,
            "via_mcp": via_mcp,
            **({"control_timings": adapter.control_timings} if via_mcp else {}),
            "worker_pid": os.getpid(),
            "success": bool(res["success"]),
            "success_at_any_step": getattr(adapter, "success_at_any_step", None),
            "wall_s": float(res["wall_s"]),
            "vlm_wall_s": round(vlm_wall_s, 2),
            **{k:res[k] for k in ("overlap_s","unoverlapped_inference_s","cold_start_inference_s","discarded_lookahead")},
            **({"motion_trace":session.trace,"scene_updates":session.updates, "usage":call_log} if session else {}),
            "sim_steps": int(adapter.total_steps),
            "planner_calls": int(res["planner_calls"]),
            "ops_executed": int(res["ops_executed"]),
            "reconciled_plans": int(res["reconciled_plans"]),
            "fault_interrupts": int(res["fault_interrupts"]),
            "goal_verified": bool(res["goal_verified"]),
            "done_refusals": int(res["done_refusals"]),
            "stale_plan_invalidations": int(res["stale_plan_invalidations"]),
            "contact_audited": auditor is not None,
            "unintended_contact_count": auditor.unintended_contact_count if auditor is not None else None,
            "unintended_contacts": auditor.summary_dicts() if auditor is not None else [],
            "input_tokens": usage_totals["input_tokens"],
            "output_tokens": usage_totals["output_tokens"],
            "total_tokens": usage_totals["total_tokens"],
            "cost_usd": round(cost_usd, 4),
            "budget_exhausted": budget_exhausted,
            "video_path": str(vid_info.get("path", "")) if vid_info.get("exists") else "",
            "reports": res.get("reports", []),
            **({"perturb": perturb} if perturb else {}),
        }
    finally:
        if session:
            session.close()
        adapter.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fulcrum Autonomous Frozen-VLM Benchmark (Sync vs Async)")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9", help="Comma-separated LIBERO task IDs, or YCB scene task names with --suite ycb_real")
    parser.add_argument(
        "--init-state", type=int, default=None, help="Single unseen LIBERO init_state_idx (shorthand for --init-states)"
    )
    parser.add_argument(
        "--init-states", default=None, help="Comma-separated unseen LIBERO init_state_idx values run per task"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.95, help="Two-sided Wilson interval confidence level, e.g. 0.95"
    )
    parser.add_argument(
        "--plan-pose-tolerance-m",
        type=float,
        default=None,
        help="Optional tracking tolerance (m) for stale-plan invalidation (default: derived from robot gripper aperture)",
    )
    parser.add_argument("--modes", default="sync,async", help="Comma-separated modes: sync,async")
    parser.add_argument("--backend", default="gemini", help="openai|anthropic|gemini|agy|claude-cli")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel OS worker processes across CPU cores")
    parser.add_argument("--via-mcp", action="store_true", help="Route LIBERO capture/tag/act calls through LiberoMcpSession MCP tools")
    parser.add_argument("--env-file", default="~/.tori/.env", help="Optional .env file for API keys")
    parser.add_argument("--out-dir", default="benchmarks", help="Directory for CSV + JSON results")
    parser.add_argument("--out-prefix", default=None, help="Optional filename prefix for CSV/JSON outputs")
    parser.add_argument("--max-usd", type=float, default=4.0, help="Per-episode model budget in USD (stops planning when reached)")
    parser.add_argument("--max-wall-s", type=float, default=300.0, help="Per-episode wall-clock budget in seconds")
    parser.add_argument(
        "--resume", action="store_true", help="Resume from existing JSON file and skip completed (task_id, init_state, mode) rows"
    )
    parser.add_argument(
        "--perturb",
        default=None,
        help="Environment robustness perturbation kind:level, kind in camera|lighting|layout|robot_init, level in small|medium|large (LIBERO only)",
    )
    parser.add_argument("--record-videos", action="store_true", help="Also save 1.0x MP4 per episode")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Open a live window showing what the robot sees (agentview + wrist) while episodes run; implies one worker",
    )
    args = parser.parse_args()
    perturb_spec = parse_perturbation(args.perturb)
    if perturb_spec is not None and (args.via_mcp or args.suite.startswith("ycb") or args.suite == "robocasa"):
        parser.error("--perturb is supported for LIBERO suites without --via-mcp")

    task_ids = [task_key(t) for t in args.tasks.split(",") if t.strip()]
    if args.init_states is not None:
        init_states = [int(t.strip()) for t in args.init_states.split(",") if t.strip()]
    elif args.init_state is not None:
        init_states = [int(args.init_state)]
    else:
        init_states = [1]
    if not task_ids or not init_states:
        parser.error("--tasks and --init-states must each list at least one integer")
    if args.watch:
        args.workers = 1  # one live window follows one robot
        WATCH_FRAME_PATH.unlink(missing_ok=True)
        subprocess.Popen([sys.executable, "-m", "agent.live_preview", "--frame-path", str(WATCH_FRAME_PATH)])
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = out_dir / "videos" if args.record_videos else None

    load_env_file(args.env_file)
    load_env_file(".env")
    provider: VLMProvider | None = create_provider(args.backend, model=args.model) if args.workers == 1 else None
    model_label = provider.name if provider is not None else f"{args.backend}:{args.model or 'default'}"

    slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in model_label)
    seeds_slug = "-".join(str(i) for i in init_states)
    mcp_tag = "_mcp" if args.via_mcp else ""
    perturb_tag = f"_perturb-{perturb_spec.kind}-{perturb_spec.level}" if perturb_spec is not None else ""
    prefix = args.out_prefix or f"{args.suite}_seeds{seeds_slug}_{slug}{mcp_tag}{perturb_tag}_sync_vs_async"
    csv_path = out_dir / f"{prefix}.csv"
    summary_csv_path = out_dir / f"{prefix}_summary.csv"
    json_path = out_dir / f"{prefix}.json"
    fields = [
        "suite",
        "task_id",
        "task_language",
        "init_state_idx",
        "mode",
        "model",
        "via_mcp",
        "worker_pid",
        "success",
        "wall_s",
        "vlm_wall_s",
        "sim_steps",
        "planner_calls",
        "ops_executed",
        "reconciled_plans",
        "fault_interrupts",
        "stale_plan_invalidations",
        "contact_audited",
        "unintended_contact_count",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "video_path",
    ]
    if perturb_spec is not None:
        fields.append("perturb")

    def _flush() -> dict[str, Any]:
        summary = summarize_episodes(rows, confidence=args.confidence) if rows else {}
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(
                {**r, "unintended_contact_count": "" if r.get("unintended_contact_count") is None else r["unintended_contact_count"]}
                for r in rows
            )
        with summary_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(summary_csv_rows(summary))
        json_path.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8")
        return summary

    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[int, int, str]] = set()
    if args.resume and json_path.exists():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        # An episode that raised before running (setup/infra error) is retried, not counted as done.
        rows = [r for r in (prev.get("episodes") or []) if not _episode_errored(r)]
        done_keys = {(task_key(r["task_id"]), int(r["init_state_idx"]), str(r["mode"])) for r in rows}

    pending_jobs: list[dict[str, Any]] = []
    for tid in task_ids:
        for init_state in init_states:
            for mode in modes:
                if (tid, init_state, mode) in done_keys:
                    print(f"[SKIP] suite={args.suite} task={tid} seed={init_state} mode={mode} (already recorded)", flush=True)
                    continue
                pending_jobs.append(
                    {
                        "suite": args.suite,
                        "task_id": tid,
                        "init_state_idx": init_state,
                        "mode": mode,
                        "max_wall_s": args.max_wall_s,
                        "max_usd": args.max_usd,
                        "record_dir": str(rec_dir) if rec_dir is not None else None,
                        "pose_tolerance_m": args.plan_pose_tolerance_m,
                        "via_mcp": args.via_mcp,
                        "perturb": args.perturb,
                    }
                )

    t_bench0 = time.monotonic()
    try:
        if args.workers > 1 and len(pending_jobs) > 1:
            print(
                f"[PARALLEL] Launching {len(pending_jobs)} episodes across {min(args.workers, len(pending_jobs))} CPU workers "
                f"(model={model_label}, via_mcp={args.via_mcp}) ...",
                flush=True,
            )
            for row in run_jobs_parallel(
                pending_jobs,
                workers=args.workers,
                backend=args.backend,
                model=args.model,
                env_file=args.env_file,
            ):
                rows.append(row)
                _flush()
                status = "PASS" if row["success"] else "FAIL"
                print(
                    f"[DONE pid={row.get('worker_pid')}] task={row['task_id']} seed={row['init_state_idx']} "
                    f"mode={row['mode']} -> {status} | wall={row['wall_s']}s (vlm={row['vlm_wall_s']}s) | "
                    f"calls={row['planner_calls']} | ops={row['ops_executed']} | tokens={row['total_tokens']}",
                    flush=True,
                )
        else:
            if provider is None:
                provider = create_provider(args.backend, model=args.model)
            for job in pending_jobs:
                tid, init_state, mode = job["task_id"], job["init_state_idx"], job["mode"]
                print(
                    f"[BENCH] suite={args.suite} task={tid} seed={init_state} mode={mode} "
                    f"model={provider.name} via_mcp={args.via_mcp} ...",
                    flush=True,
                )
                rows.append(_run_or_record_error(args, provider, tid, init_state, mode, rec_dir))
                _flush()
                row = rows[-1]
                status = "PASS" if row["success"] else "FAIL"
                print(
                    f"  -> {status} | wall={row['wall_s']}s (vlm={row['vlm_wall_s']}s) | "
                    f"calls={row['planner_calls']} | ops={row['ops_executed']} | tokens={row['total_tokens']}",
                    flush=True,
                )
                if len(pending_jobs) > 1:
                    time.sleep(2.5)
    finally:
        if provider is not None:
            provider.close()

    total_wall = round(time.monotonic() - t_bench0, 2)
    summary = _flush()
    print(f"\n[SUMMARY total_wall={total_wall}s workers={args.workers}] {json.dumps(summary, indent=2)}")
    print(f"[SAVED] {csv_path} & {summary_csv_path} & {json_path}")
    return 0


def _run_or_record_error(
    args: argparse.Namespace,
    provider: VLMProvider,
    tid: int,
    init_state: int,
    mode: str,
    rec_dir: Path | None,
) -> dict[str, Any]:
    """Run one episode; an episode crash is recorded as an explicit failed row with its error."""
    try:
        return run_episode(
            suite=args.suite,
            task_id=tid,
            init_state_idx=init_state,
            mode=mode,
            provider=provider,
            max_wall_s=args.max_wall_s,
            record_dir=rec_dir,
            pose_tolerance_m=args.plan_pose_tolerance_m,
            via_mcp=args.via_mcp,
            max_usd=args.max_usd,
            live_preview_path=WATCH_FRAME_PATH if args.watch else None,
            perturb=args.perturb,
        )
    except Exception as exc:
        return {
            "suite": args.suite,
            "task_id": tid,
            "task_language": "",
            "init_state_idx": init_state,
            "mode": mode,
            "model": provider.name,
            "via_mcp": args.via_mcp,
            "worker_pid": os.getpid(),
            "success": False,
            "wall_s": 0.0,
            "vlm_wall_s": 0.0,
            "sim_steps": 0,
            "planner_calls": 0,
            "ops_executed": 0,
            "reconciled_plans": 0,
            "fault_interrupts": 0,
            "stale_plan_invalidations": 0,
            "contact_audited": False,
            "unintended_contact_count": None,
            "unintended_contacts": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "video_path": "",
            "reports": [f"episode_error: {exc}"],
        }


if __name__ == "__main__":
    raise SystemExit(main())
