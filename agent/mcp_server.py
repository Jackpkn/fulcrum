"""Standard stdio MCP Server exposing Fulcrum's zero-copy SHM robot kernel directly
to Claude Code, Gemini CLI, Codex, Cursor, or any MCP-compatible coding agent.

Zero HTTP, zero WebSocket, zero UDP between MCP server and robot kernel — reads and
commands go straight through POSIX `mmap` shared memory (`FulcrumShmClient`).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from agent.shm_client import FulcrumShmClient

TOOLS: list[dict[str, Any]] = [
    {
        "name": "observe_world",
        "description": "Read live 60-200 Hz ObjectSlot registry, SkillCache priors, delta events, and 1 kHz robot telemetry from shared memory (~100 ns).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "pick",
        "description": "Execute swept-volume verified grasp on a tracked object by label + instance_id. Fail-fast SafetyFault on collision/blocker.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "instance_id": {"type": "integer", "default": 1},
                "allow_auto_clear": {"type": "boolean", "default": True},
            },
            "required": ["label"],
        },
    },
    {
        "name": "place",
        "description": "Execute swept-volume verified transport and force-terminated touchdown placement at [x, y, z].",
        "inputSchema": {
            "type": "object",
            "properties": {"xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
            "required": ["xyz"],
        },
    },
    {
        "name": "stack",
        "description": "Verify surface flatness + CoM support stability, then stack top_label onto base_label. Refuses with UnstableStack if unstable.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_label": {"type": "string"},
                "base_label": {"type": "string"},
                "top_instance": {"type": "integer", "default": 1},
                "base_instance": {"type": "integer", "default": 1},
                "allow_auto_clear": {"type": "boolean", "default": True},
            },
            "required": ["top_label", "base_label"],
        },
    },
    {
        "name": "flip",
        "description": "Execute swept-verified 180-degree physical flip of an object around an axis.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "instance_id": {"type": "integer", "default": 1},
                "axis": {"type": "array", "items": {"type": "number"}, "default": [1.0, 0.0, 0.0]},
                "angle_rad": {"type": "number", "default": 3.14159265},
                "allow_auto_clear": {"type": "boolean", "default": True},
            },
            "required": ["label"],
        },
    },
    {
        "name": "emergency_stop",
        "description": "Engage immediate 1 ms gravity-compensated SafeHold.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_rpc(client: FulcrumShmClient, msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "fulcrum-mcp", "version": "0.1.0"},
            "capabilities": {"tools": {}},
        }
    elif method == "notifications/initialized":
        return None
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        if name == "observe_world":
            payload = client.observe_world()
        elif name == "pick":
            payload = client.pick(
                args["label"],
                int(args.get("instance_id", 1)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        elif name == "place":
            xyz = args["xyz"]
            payload = client.place((float(xyz[0]), float(xyz[1]), float(xyz[2])))
        elif name == "stack":
            payload = client.stack(
                args["top_label"],
                args["base_label"],
                int(args.get("top_instance", 1)),
                int(args.get("base_instance", 1)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        elif name == "flip":
            ax = args.get("axis", [1.0, 0.0, 0.0])
            payload = client.flip(
                args["label"],
                int(args.get("instance_id", 1)),
                axis=(float(ax[0]), float(ax[1]), float(ax[2])),
                angle_rad=float(args.get("angle_rad", 3.14159265)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        elif name == "emergency_stop":
            payload = client.emergency_stop()
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
        result = {"content": [{"type": "text", "text": json.dumps(payload)}]}
    else:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}

    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fulcrum stdio MCP server over zero-copy SHM")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    args = parser.parse_args()

    with FulcrumShmClient(args.shm_path) as client:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            resp = handle_rpc(client, json.loads(line))
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
