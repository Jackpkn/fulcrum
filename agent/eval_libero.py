"""Live real-benchmark LIBERO-Long evaluation runner driven by any multimodal VLM.

Connects a frozen frontier/open VLM (`OpenAI`, `Anthropic`, `Gemini`) to `LiberoAdapter`
using Fulcrum's pure C11/NEON RGB-D perception (`libfulcrum_memory.dylib`, ZERO ground-truth
body peeking!) and consolidated native skills (`tag_object`, `carry`, `insert`, `pick`,
`place`, `push`, `press`). Evaluates strictly with LIBERO's official `env.check_success()`.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import time
from typing import Any

from agent.platforms.libero_adapter import LiberoAdapter
from agent.providers import create_provider, load_env_file

LIBERO_STRATEGY_PROMPT = """You control a real 7-DoF Franka Emika Panda arm in a LIBERO tabletop environment through Fulcrum's verified manipulation harness.
You receive live `agentview` (front-overhead) RGB overlaid with Set-of-Mark badges `[1], [2], ...` for 3D depth-discovered clusters, plus `robot0_eye_in_hand` wrist RGB, plus 3D cluster centroids and half-extents.

Return ONLY valid JSON:
{"tool": "<tool_name>", "args": {...}, "reason": "one concise sentence"}

Available native tools:
- `tag_object`: {"cluster_id": int, "label": str, "is_container": bool}
  ALWAYS visually identify and tag the relevant objects/containers `[id]` BEFORE manipulating them!
  Set `is_container: true` for baskets, bowls, plates, caddies, or pots.
- `carry`: {"label": str, "target_label": str (optional), "target_xyz": [x,y,z] (optional)}
  Preferred consolidated pick-and-place skill. Use `target_label` when placing onto a plate/stove or inside a basket.
  For "to the right of X", compute `target_xyz` offset +0.11m along +Y from X's centroid (camera looks from +X toward -X, so +Y is image-right!).
- `insert`: {"source_label": str, "receptacle_label": str} — drop/insert object into basket/caddy/bowl.
- `pick`: {"label": str}
- `place`: {"xyz": [x, y, z]}
- `push`: {"label": str, "target_xyz": [x, y, z]}
- `press`: {"label": str}
- `done`: {} — call ONLY once every subgoal in the task instruction is visibly complete.

Rules:
- Never hardcode coordinates when a cluster badge `[id]` is visible — tag it first, then use `carry` or `insert`.
- Check `history` carefully so you don't repeat already-completed items."""


def run_libero_episode(
    suite: str,
    task_id: int,
    *,
    init_idx: int = 0,
    provider_name: str = "gemini",
    model: str | None = "gemini-3-flash-preview",
    max_turns: int = 12,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    provider = create_provider(provider_name, model=model)
    adapter = LiberoAdapter(suite_name=suite, task_id=task_id, init_state_idx=init_idx)
    history: list[dict[str, Any]] = []
    t0 = time.monotonic()
    try:
        world = adapter.observe_world()
        task_lang = world["task"]
        print(f"\n=== [LIBERO {suite} task={task_id} init={init_idx}] {task_lang!r} ===")
        print(f"    table_z={world['table_z']} | depth_clusters={len(world['clusters'])}")

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            ov0, _, _ = adapter.render_som_views_b64()
            (out_dir / f"{suite}_t{task_id}_i{init_idx}_start.png").write_bytes(base64.b64decode(ov0))

        for turn in range(1, max_turns + 1):
            world = adapter.observe_world()
            if world["success"]:
                print(f"[SUCCESS] Official LIBERO check_success()=True at turn {turn - 1}!")
                break
            ov_b64, wr_b64, proj = adapter.render_som_views_b64()
            compact_world = {
                "table_z": world["table_z"],
                "ee_pos": world["telemetry"]["ee_pos"],
                "objects": [
                    {"label": o["label"], "pos": o["pos_world"], "half_extents": o["half_extents"]}
                    for o in world["objects"]
                ],
                "clusters": proj,
                "history": history[-8:],
            }

            t_vlm = time.monotonic()
            decision = provider.decide_tool_call(
                LIBERO_STRATEGY_PROMPT,
                compact_world,
                task_lang,
                images_b64=[("agentview", ov_b64), ("robot0_eye_in_hand", wr_b64)],
            )
            vlm_s = time.monotonic() - t_vlm
            calls = decision if isinstance(decision, list) else [decision]
            stopped = False
            for step_call in calls:
                if not isinstance(step_call, dict):
                    continue
                tool = str(step_call.get("tool", "done")).strip().lower()
                targs = step_call.get("args") or {}
                reason = str(step_call.get("reason", ""))
                print(f"  [T{turn}] ({vlm_s:.2f}s) {tool}({targs}) | {reason}")

                if tool == "done":
                    stopped = True
                    break
                try:
                    rec = adapter.execute_skill(tool, targs)
                except Exception as exc:
                    rec = {"ok": False, "error": str(exc)}
                ok = bool(rec.get("ok"))
                succ_now = adapter.check_success()
                print(f"       -> ok={ok} steps={adapter.total_steps} check_success={succ_now}")
                history.append({"turn": turn, "tool": tool, "args": targs, "ok": ok, "success": succ_now})
                if succ_now:
                    print(f"[SUCCESS] Official LIBERO check_success()=True on turn {turn}!")
                    stopped = True
                    break
            if stopped:
                break

        final_success = adapter.check_success()
        if out_dir is not None:
            ov_end, _, _ = adapter.render_som_views_b64()
            (out_dir / f"{suite}_t{task_id}_i{init_idx}_end.png").write_bytes(base64.b64decode(ov_end))

        result = {
            "suite": suite,
            "task_id": task_id,
            "init_idx": init_idx,
            "task": task_lang,
            "success": final_success,
            "turns": len(history),
            "env_steps": adapter.total_steps,
            "wall_s": round(time.monotonic() - t0, 2),
            "history": history,
        }
        print(
            f"--- RESULT task={task_id} | official_success={final_success} | "
            f"turns={len(history)} | env_steps={adapter.total_steps} | wall={result['wall_s']}s ---"
        )
        return result
    finally:
        adapter.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Fulcrum + VLM on real LIBERO-Long tasks")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--tasks", default="0,1,4", help="Comma-separated LIBERO task IDs")
    parser.add_argument("--init-idx", type=int, default=0)
    parser.add_argument("--env-file", default="~/.tori/.env")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-3-flash-preview")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--out-dir", default="/tmp/libero_eval")
    args = parser.parse_args()

    load_env_file(args.env_file)
    task_ids = [int(x.strip()) for x in args.tasks.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    results = []
    for tid in task_ids:
        results.append(
            run_libero_episode(
                args.suite,
                tid,
                init_idx=args.init_idx,
                provider_name=args.provider,
                model=args.model,
                max_turns=args.max_turns,
                out_dir=out_dir,
            )
        )
    passed = sum(1 for r in results if r["success"])
    summary = {
        "suite": args.suite,
        "provider": f"{args.provider}:{args.model}",
        "passed": passed,
        "total": len(results),
        "success_rate": round(passed / max(1, len(results)), 4),
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== LIBERO SUMMARY: {passed}/{len(results)} ({summary['success_rate']*100:.1f}%) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
