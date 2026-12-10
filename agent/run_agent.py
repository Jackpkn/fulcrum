"""Minimal standalone agent loop connecting any VLMProvider to a live Fulcrum daemon over SHM."""

from __future__ import annotations

import argparse
import json
import sys

from agent.providers import create_provider
from agent.shm_client import FulcrumShmClient

SYSTEM_PROMPT = """You control a physical 7-DoF robot through Fulcrum's safety-verified manipulation kernel.
Return ONLY valid JSON:
{"tool": "pick|place|stack|flip|emergency_stop|done", "args": {...}, "reason": "short explanation"}
Never invent coordinates when an object label exists in world.objects.
If a receipt returns fault.kind == "BlockedBy", either re-run with allow_auto_clear=true or pick+place the blocker aside first."""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a VLM provider against Fulcrum SHM daemon")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    parser.add_argument("--provider", default="openai", help="openai | anthropic | gemini | local")
    parser.add_argument("--model", default=None, help="Exact model ID (overrides env default)")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    parser.add_argument("--goal", required=True, help="Natural language manipulation goal")
    parser.add_argument("--max-turns", type=int, default=8)
    args = parser.parse_args()

    provider = create_provider(args.provider, model=args.model, base_url=args.base_url)
    print(f"[fulcrum] provider={provider.name} shm={args.shm_path} goal={args.goal!r}")

    with FulcrumShmClient(args.shm_path) as client:
        last_receipt: dict | None = None
        for turn in range(1, args.max_turns + 1):
            world = client.observe_world()
            if last_receipt is not None:
                world["last_receipt"] = last_receipt
            decision = provider.decide_tool_call(SYSTEM_PROMPT, world, args.goal)
            tool = str(decision.get("tool", "done")).strip().lower()
            targs = decision.get("args") or {}
            print(f"[turn {turn}] tool={tool} args={targs} reason={decision.get('reason', '')}")

            if tool == "done":
                return 0
            if tool == "pick":
                last_receipt = client.pick(
                    targs["label"],
                    int(targs.get("instance_id", 1)),
                    allow_auto_clear=bool(targs.get("allow_auto_clear", True)),
                )
            elif tool == "place":
                xyz = targs["xyz"]
                last_receipt = client.place((float(xyz[0]), float(xyz[1]), float(xyz[2])))
            elif tool == "stack":
                last_receipt = client.stack(
                    targs["top_label"],
                    targs["base_label"],
                    int(targs.get("top_instance", 1)),
                    int(targs.get("base_instance", 1)),
                    allow_auto_clear=bool(targs.get("allow_auto_clear", True)),
                )
            elif tool == "flip":
                ax = targs.get("axis", [1.0, 0.0, 0.0])
                last_receipt = client.flip(
                    targs["label"],
                    int(targs.get("instance_id", 1)),
                    axis=(float(ax[0]), float(ax[1]), float(ax[2])),
                    angle_rad=float(targs.get("angle_rad", 3.14159265)),
                    allow_auto_clear=bool(targs.get("allow_auto_clear", True)),
                )
            elif tool == "emergency_stop":
                last_receipt = client.emergency_stop()
            else:
                print(f"[turn {turn}] unknown tool: {tool}", file=sys.stderr)
                return 1
            print(f"[turn {turn}] receipt={json.dumps(last_receipt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
