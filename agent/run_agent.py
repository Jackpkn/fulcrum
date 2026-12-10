"""Live multimodal VLM agent loop driving Fulcrum over zero-copy SHM with Set-of-Mark RGB vision."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from agent.camera_sensor import capture_camera_png_b64
from agent.platforms.fulcrum_shm_adapter import FulcrumShmAdapter
from agent.providers import create_provider, load_env_file

SYSTEM_PROMPT = """You control a real 7-DoF Franka Emika Panda robot through Fulcrum's safety-verified manipulation kernel.
You receive live calibrated RGB camera views (`overhead_cam` and `wrist_cam`) overlaid with Set-of-Mark badges `[1], [2], ...` for discovered 3D clusters, plus `world.objects` (already tagged) and `world.clusters` (3D centroid & half_extents in meters).

Return ONLY valid JSON:
{"tool": "<tool_name>", "args": {...}, "reason": "one concise sentence"}

Available tools:
- `tag_object`: {"cluster_id": int, "label": str, "material": "wood|plastic|metal|ceramic|glass", "is_container": bool, "has_liquid": bool}
  ALWAYS tag any unlabeled cluster `[id]` you see before manipulating it!
- `carry`: {"label": str, "target_label": str (optional), "target_xyz": [x,y,z] (optional)} — preferred consolidated self-checking pick+place!
- `pick`: {"label": str, "allow_auto_clear": true}
- `place`: {"xyz": [x, y, z]}
- `stack`: {"top_label": str, "base_label": str, "allow_auto_clear": true}
- `flip`: {"label": str, "axis": [1,0,0], "angle_rad": 3.14159}
- `push`: {"label": str, "target_xyz": [x, y, z]} — use for wide objects whose min(hx, hy)*2 > 0.08m (too wide for the 8cm gripper jaws)!
- `pour`: {"source_label": str, "target_label": str} — pours liquid from source container into target container!
- `pull_articulated`: {"handle_label": str, "pull_axis_hint": [0,-1,0], "distance_m": 0.11} — pulls drawers/doors at any unknown yaw!
- `press`: {"label": str, "axis": [0,0,-1], "force_n": 4.5} — compliant button/switch press!
- `insert`: {"source_label": str, "receptacle_label": str} — coaxial insertion into a receptacle!
- `done`: {} — call ONLY when all parts of the user goal have succeeded in history!

Rules:
- Never guess or hardcode object poses: tag clusters visually from the RGB badges `[1], [2], ...` first.
- Keep objects safely separated when choosing free tabletop `target_xyz`.
- Check `history` so you do not repeat already-completed steps."""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a live multimodal VLM against Fulcrum SHM daemon")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    parser.add_argument("--xml-path", default="/tmp/fulcrum_scene.xml")
    parser.add_argument("--env-file", default="~/.tori/.env")
    parser.add_argument("--provider", default="gemini", help="openai | anthropic | gemini | local")
    parser.add_argument("--model", default=None, help="Exact model ID (overrides env default)")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    parser.add_argument("--goal", required=True, help="Natural language manipulation goal")
    parser.add_argument("--max-turns", type=int, default=12)
    args = parser.parse_args()

    load_env_file(args.env_file)
    provider = create_provider(args.provider, model=args.model, base_url=args.base_url)
    print(f"[fulcrum-vlm] provider={provider.name} shm={args.shm_path} goal={args.goal!r}")

    adapter = FulcrumShmAdapter(shm_path=args.shm_path, xml_path=args.xml_path)
    history: list[dict[str, Any]] = []
    t_ep = time.monotonic()
    try:
        for turn in range(1, args.max_turns + 1):
            world = adapter.observe_world()
            ov_b64, ov_meta = capture_camera_png_b64(adapter.client, xml_path=args.xml_path, camera="overhead_cam")
            wr_b64, _ = capture_camera_png_b64(adapter.client, xml_path=args.xml_path, camera="wrist_cam")
            compact_world = {
                "ee_pos": world["telemetry"]["ee_pos"],
                "jaw_width_m": world["telemetry"]["jaw_width_m"],
                "objects": [
                    {
                        "label": o["label"],
                        "pos": o["pos_world"],
                        "half_extents": o["half_extents"],
                        "visibility": o["visibility"],
                    }
                    for o in world["objects"]
                ],
                "clusters": [
                    {
                        "cluster_id": c["cluster_id"],
                        "tagged": c["tagged_label"],
                        "pixel_uv": c["pixel_uv"],
                        "centroid": c["centroid"],
                        "half_extents": c["half_extents"],
                    }
                    for c in ov_meta["clusters"]
                ],
                "history": history[-8:],
            }

            t_vlm = time.monotonic()
            decision = provider.decide_tool_call(
                SYSTEM_PROMPT,
                compact_world,
                args.goal,
                images_b64=[("overhead_cam", ov_b64), ("wrist_cam", wr_b64)],
            )
            vlm_s = time.monotonic() - t_vlm
            tool = str(decision.get("tool", "done")).strip().lower()
            targs = decision.get("args") or {}
            reason = str(decision.get("reason", ""))
            print(f"[T{turn}] ({vlm_s:.2f}s) {tool}({targs}) | {reason}")

            if tool == "done":
                print(f"[DONE] turns={turn} wall={time.monotonic() - t_ep:.1f}s")
                return 0
            try:
                receipt = adapter.execute_skill(tool, targs)
            except Exception as exc:
                receipt = {"ok": False, "error": str(exc)}
            print(f"       -> ok={receipt.get('ok')} fault={receipt.get('fault', {}).get('kind', receipt.get('error', 'None'))}")
            history.append({"turn": turn, "tool": tool, "args": targs, "ok": receipt.get("ok"), "fault": receipt.get("fault", {}).get("kind")})
    finally:
        adapter.close()
    print(f"[MAX_TURNS] wall={time.monotonic() - t_ep:.1f}s")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
