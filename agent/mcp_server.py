"""Standard stdio MCP Server exposing Fulcrum's zero-copy SHM robot kernel directly
to Claude Code, Gemini CLI, Codex, Cursor, or any MCP-compatible coding agent.

Zero HTTP, zero WebSocket, zero UDP between MCP server and robot kernel — reads and
commands go straight through POSIX `mmap` shared memory (`FulcrumShmClient`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from agent.contact_lab import mcp as contact_mcp
from agent.open_lab import mcp as vision_mcp
from agent.panda_lab import mcp as panda_mcp
from agent.bimanual_mcp import BIMANUAL_TOOLS, BimanualMcpSession
from agent.camera_sensor import capture_camera_png_b64
from agent.libero_mcp import LIBERO_TOOLS, LiberoMcpSession
from agent.scene_predicates import enrich_world_state
from agent.shm_client import FulcrumShmClient


class LazyShmSession:
    """Lazily attaches to POSIX SHM and transparently re-attaches if fulcrum_daemon restarts."""

    def __init__(self, shm_path: str | Path) -> None:
        self._path = Path(shm_path)
        self._client: FulcrumShmClient | None = None
        self._inode: int | None = None

    def get(self) -> FulcrumShmClient:
        if not self._path.is_file():
            self.close()
            raise RuntimeError(
                f"Fulcrum daemon is not running (missing {self._path}). "
                f"Start it with: fulcrum_daemon --scene arena --realtime-scale 1.0 --shm-path {self._path}"
            )
        st = os.stat(self._path)
        if self._client is None or self._inode != st.st_ino:
            self.close()
            self._client = FulcrumShmClient(self._path)
            self._inode = st.st_ino
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._inode = None

TOOLS: list[dict[str, Any]] = [
    {
        "name": "observe_world",
        "description": "Read live 60-200 Hz tagged ObjectSlots, unlabeled foreground 3D clusters ([1],[2],...), SkillCache priors, delta events, and 1 kHz robot telemetry from shared memory (~30 us).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "capture_view",
        "description": "Capture a live calibrated RGB camera image (`overhead_cam` or `wrist_cam`) with Set-of-Mark unlabeled cluster badges `[1], [2], ...` projected from 3D sensors so you can visually discover unknown objects and call `tag_object`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "camera": {"type": "string", "default": "overhead_cam", "enum": ["overhead_cam", "wrist_cam"]},
            },
        },
    },
    {
        "name": "tag_object",
        "description": "Bind a semantic label and physical priors to a live unlabeled 3D cluster (`cluster_id`) discovered via `capture_view` or `observe_world` (zero hardcoded coordinates!). System 2 tracks it automatically even if a human slides or rotates it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "integer"},
                "label": {"type": "string"},
                "instance_id": {"type": "integer", "default": 1},
                "material": {"type": "string", "default": "unknown"},
                "fragility": {"type": "number", "default": 0.3},
                "is_container": {"type": "boolean", "default": False},
                "has_liquid": {"type": "boolean", "default": False},
            },
            "required": ["cluster_id", "label"],
        },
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
        "name": "push",
        "description": "Non-prehensile compliant push/slide for wide or heavy objects that cannot fit in the gripper jaws.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "instance_id": {"type": "integer", "default": 1},
            },
            "required": ["label", "target_xyz"],
        },
    },
    {
        "name": "pour",
        "description": "Verified SO(3) liquid/particle pour from `source_label` container into `target_label` container (respecting wrist length & live target pose).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_label": {"type": "string"},
                "target_label": {"type": "string"},
                "source_instance": {"type": "integer", "default": 1},
                "target_instance": {"type": "integer", "default": 1},
                "angle_rad": {"type": "number", "default": 1.82},
                "allow_auto_clear": {"type": "boolean", "default": True},
            },
            "required": ["source_label", "target_label"],
        },
    },
    {
        "name": "pull_articulated",
        "description": "Compliant articulated pull for drawers or sliding doors at ANY unknown yaw angle (adapts slide axis online from constrained motion).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "handle_label": {"type": "string"},
                "instance_id": {"type": "integer", "default": 1},
                "pull_axis_hint": {"type": "array", "items": {"type": "number"}, "default": [0.0, -1.0, 0.0]},
                "distance_m": {"type": "number", "default": 0.12},
            },
            "required": ["handle_label"],
        },
    },
    {
        "name": "carry",
        "description": "Consolidated self-checking pick-and-place skill: dry-runs BOTH grasp and destination reachability BEFORE moving, picks with orientation alignment, places onto `target_label` or `target_xyz`, verifies physical placement error in System 2, and performs bounded recovery on near-miss.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "target_label": {"type": "string"},
                "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "instance_id": {"type": "integer", "default": 1},
                "target_instance": {"type": "integer", "default": 1},
                "allow_auto_clear": {"type": "boolean", "default": True},
            },
            "required": ["label"],
        },
    },
    {
        "name": "press",
        "description": "Torque-sensed compliant button/switch/knob press using the 1 kHz MomentumObserver (approaches with closed fingers, advances smoothly at 0.10 m/s until contact force reaches `force_n`, holds briefly, and retracts).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "instance_id": {"type": "integer", "default": 1},
                "axis": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.0, -1.0]},
                "force_n": {"type": "number", "default": 5.0},
            },
            "required": ["label"],
        },
    },
    {
        "name": "insert",
        "description": "Coaxial compliant insertion of `source_label` into `receptacle_label` using 1 kHz MomentumObserver touchdown seating.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_label": {"type": "string"},
                "receptacle_label": {"type": "string"},
                "source_instance": {"type": "integer", "default": 1},
                "receptacle_instance": {"type": "integer", "default": 1},
                "allow_auto_clear": {"type": "boolean", "default": True},
            },
            "required": ["source_label", "receptacle_label"],
        },
    },
    {
        "name": "execute_plan",
        "description": "Execute a multi-step sequence of Fulcrum 1 kHz skills continuously with ZERO VLM pause between steps, stopping immediately (fail-fast) on any safety fault and returning live 3D containment predicates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string"},
                            "args": {"type": "object"},
                        },
                        "required": ["skill", "args"],
                    },
                },
            },
            "required": ["steps"],
        },
    },
    {
        "name": "emergency_stop",
        "description": "Engage immediate 1 ms gravity-compensated SafeHold.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_trace",
        "description": "Read structured flight-recorder timing & jitter traces (plan_us, blocker_diag_us, 1 kHz tick avg/p99/max, CCD count, stage timings, exact fault link name) directly from shared memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd_id": {"type": "integer", "default": 0},
                "limit": {"type": "integer", "default": 5},
            },
        },
    },
]


ALL_TOOLS: list[dict[str, Any]] = TOOLS + BIMANUAL_TOOLS + LIBERO_TOOLS + contact_mcp.TOOLS + vision_mcp.TOOLS + panda_mcp.TOOLS


def handle_rpc(
    client_or_session: FulcrumShmClient | LazyShmSession,
    msg: dict[str, Any],
    libero_session: LiberoMcpSession | None = None,
    bimanual_session: BimanualMcpSession | None = None,
) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "fulcrum-mcp", "version": "0.2.0"},
            "capabilities": {"tools": {}},
        }
    elif method == "notifications/initialized":
        return None
    elif method == "tools/list":
        result = {"tools": ALL_TOOLS}
    elif method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name in ("panda_scan", "panda_run"):
                return {"jsonrpc": "2.0", "id": req_id, "result": panda_mcp.handle(name, args)}
            if name in ("vision_scan", "vision_execute"):
                return {"jsonrpc": "2.0", "id": req_id, "result": vision_mcp.handle(name, args)}
            if name.startswith("contact_"):
                return {"jsonrpc": "2.0", "id": req_id, "result": contact_mcp.handle(name, args)}
            if name.startswith("libero_"):
                if libero_session is None:
                    raise RuntimeError("LIBERO session not initialized on this RPC handler.")
                return {"jsonrpc": "2.0", "id": req_id, "result": libero_session.handle_tool(name, args)}
            if name.startswith("bimanual_"):
                bim = bimanual_session or BimanualMcpSession()
                return {"jsonrpc": "2.0", "id": req_id, "result": bim.handle_tool(name, args)}
            client = (
                client_or_session.get()
                if isinstance(client_or_session, LazyShmSession)
                else client_or_session
            )
            if name == "observe_world":
                payload = enrich_world_state(client.observe_world())
            elif name == "capture_view":
                cam = str(args.get("camera", "overhead_cam"))
                xml_path = os.environ.get("FULCRUM_SCENE_XML", "/tmp/fulcrum_scene.xml")
                b64, meta = capture_camera_png_b64(client, xml_path=xml_path, camera=cam)
                result = {
                    "content": [
                        {"type": "image", "data": b64, "mimeType": "image/png"},
                        {"type": "text", "text": json.dumps(meta)},
                    ]
                }
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            elif name == "tag_object":
                payload = client.tag_object(
                    int(args["cluster_id"]),
                    str(args["label"]),
                    int(args.get("instance_id", 1)),
                    material=str(args.get("material", "unknown")),
                    fragility=float(args.get("fragility", 0.3)),
                    is_container=bool(args.get("is_container", False)),
                    has_liquid=bool(args.get("has_liquid", False)),
                )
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
            elif name == "push":
                xyz = args["target_xyz"]
                payload = client.push(
                    args["label"],
                    (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                    int(args.get("instance_id", 1)),
                )
            elif name == "pour":
                payload = client.pour(
                    args["source_label"],
                    args["target_label"],
                    int(args.get("source_instance", 1)),
                    int(args.get("target_instance", 1)),
                    angle_rad=float(args.get("angle_rad", 1.82)),
                    allow_auto_clear=bool(args.get("allow_auto_clear", True)),
                )
            elif name == "pull_articulated":
                ax = args.get("pull_axis_hint", [0.0, -1.0, 0.0])
                payload = client.pull_articulated(
                    args["handle_label"],
                    instance_id=int(args.get("instance_id", 1)),
                    pull_axis_hint=(float(ax[0]), float(ax[1]), float(ax[2])),
                    distance_m=float(args.get("distance_m", 0.12)),
                )
            elif name == "carry":
                xyz_raw = args.get("target_xyz")
                xyz_t = (float(xyz_raw[0]), float(xyz_raw[1]), float(xyz_raw[2])) if xyz_raw is not None else None
                payload = client.carry(
                    args["label"],
                    target_label=args.get("target_label"),
                    target_xyz=xyz_t,
                    instance_id=int(args.get("instance_id", 1)),
                    target_instance=int(args.get("target_instance", 1)),
                    allow_auto_clear=bool(args.get("allow_auto_clear", True)),
                )
            elif name == "press":
                ax = args.get("axis", [0.0, 0.0, -1.0])
                payload = client.press(
                    args["label"],
                    instance_id=int(args.get("instance_id", 1)),
                    axis=(float(ax[0]), float(ax[1]), float(ax[2])),
                    force_n=float(args.get("force_n", 5.0)),
                )
            elif name == "insert":
                payload = client.insert(
                    args["source_label"],
                    args["receptacle_label"],
                    source_instance=int(args.get("source_instance", 1)),
                    receptacle_instance=int(args.get("receptacle_instance", 1)),
                    allow_auto_clear=bool(args.get("allow_auto_clear", True)),
                )
            elif name == "execute_plan":
                results = []
                all_ok = True
                for st in args.get("steps") or []:
                    st_name = str(st.get("skill", ""))
                    st_args = dict(st.get("args") or {})
                    sub_resp = handle_rpc(
                        client,
                        {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": st_name, "arguments": st_args}},
                        libero_session=libero_session,
                    )
                    sub_txt = (sub_resp or {}).get("result", {}).get("content", [{}])[0].get("text", "{}")
                    sub_payload = json.loads(sub_txt)
                    results.append({"skill": st_name, **sub_payload})
                    if not sub_payload.get("ok"):
                        all_ok = False
                        break
                ew = enrich_world_state(client.observe_world())
                payload = {
                    "ok": all_ok,
                    "steps_executed": results,
                    "gripper_state": ew["gripper_state"],
                    "containment": ew["containment"],
                }
            elif name == "emergency_stop":
                payload = client.emergency_stop()
            elif name == "get_trace":
                payload = {
                    "traces": client.get_traces(
                        cmd_id=int(args.get("cmd_id", 0)),
                        limit=int(args.get("limit", 5)),
                    )
                }
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
            result = {"content": [{"type": "text", "text": json.dumps(payload)}]}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}

    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fulcrum stdio MCP server over zero-copy SHM")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    args = parser.parse_args()

    # Reserve real fd 1 exclusively for JSON-RPC frames; redirect both Python sys.stdout
    # AND OS fd 1 (C/C++ libraries like LIBERO/MuJoCo/OpenGL/Torch) to stderr so nothing
    # can ever corrupt the stdio MCP stream.
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    rpc_out = os.fdopen(rpc_fd, "w", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr

    session = LazyShmSession(args.shm_path)
    libero_session = LiberoMcpSession()
    bimanual_session = BimanualMcpSession()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            resp = handle_rpc(
                session,
                json.loads(line),
                libero_session=libero_session,
                bimanual_session=bimanual_session,
            )
            if resp is not None:
                rpc_out.write(json.dumps(resp) + "\n")
                rpc_out.flush()
    finally:
        libero_session.close()
        session.close()
        rpc_out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
