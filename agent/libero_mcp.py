"""Modular LIBERO MCP tool definitions and stateful session handler for Antigravity / Claude / Codex.

Keeps `agent/mcp_server.py` lean and SOLID: lazily boots a `LiberoAdapter` ONLY when a client calls
`libero_load`, returns live `384x384` Set-of-Mark `image/png` blocks via `libero_capture_view`,
and executes all verified physical skills (`tag_object`, `carry`, `insert`, `pick`, `place`,
`push`, `pull_articulated`, `press`) reporting LIBERO's official `env.check_success()`.
"""

from __future__ import annotations

import contextlib
import json
import sys
from typing import Any

LIBERO_TOOLS: list[dict[str, Any]] = [
    {
        "name": "libero_load",
        "description": "Load a real official LIBERO benchmark task (e.g. `libero_10` / LIBERO-Long task 0..9, `libero_spatial`, `libero_object`, `libero_goal`) and return its language goal, auto-estimated table_z, and depth-discovered 3D clusters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {"type": "string", "default": "libero_10"},
                "task_id": {"type": "integer", "default": 0},
                "init_state_idx": {"type": "integer", "default": 0},
            },
        },
    },
    {
        "name": "libero_capture_view",
        "description": "Capture live `384x384` calibrated RGB images (`agentview` with Set-of-Mark `[1],[2],...` badges + `robot0_eye_in_hand` wrist view) and 3D cluster geometry from the loaded LIBERO scene.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "libero_tag_object",
        "description": "Bind a semantic label to one or more depth-discovered LIBERO clusters (`cluster_id` or `tags` batch list).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "integer"},
                "label": {"type": "string"},
                "is_container": {"type": "boolean", "default": False},
                "tags": {
                    "type": "array",
                    "description": "Optional batch list of {cluster_id, label, is_container} to tag multiple objects in one call.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cluster_id": {"type": "integer"},
                            "label": {"type": "string"},
                            "is_container": {"type": "boolean", "default": False},
                        },
                        "required": ["cluster_id", "label"],
                    },
                },
            },
        },
    },
    {
        "name": "libero_act",
        "description": "Execute a verified Fulcrum skill (`carry`, `insert`, `pick`, `place`, `push`, `pull_articulated`, `press`) in the active LIBERO environment and return official `env.check_success()`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "enum": ["carry", "insert", "pick", "place", "push", "pull_articulated", "press"],
                },
                "args": {"type": "object"},
            },
            "required": ["skill", "args"],
        },
    },
]


class LiberoMcpSession:
    """Holds one lazily-loaded `LiberoAdapter` across MCP turns."""

    def __init__(self) -> None:
        self._adapter: Any = None

    def _require(self) -> Any:
        if self._adapter is None:
            raise RuntimeError("No LIBERO task loaded. Call `libero_load(suite='libero_10', task_id=...)` first.")
        return self._adapter

    def handle_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        with contextlib.redirect_stdout(sys.stderr):
            return self._handle_tool_inner(name, args)

    def _handle_tool_inner(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "libero_load":
            from agent.platforms.libero_adapter import LiberoAdapter

            self.close()
            self._adapter = LiberoAdapter(
                suite_name=str(args.get("suite", "libero_10")),
                task_id=int(args.get("task_id", 0)),
                init_state_idx=int(args.get("init_state_idx", 0)),
            )
            world = self._adapter.observe_world()
            return {"content": [{"type": "text", "text": json.dumps(world)}]}

        adapter = self._require()
        if name == "libero_capture_view":
            world = adapter.observe_world()
            ov_b64, wr_b64, proj = adapter.render_som_views_b64()
            meta = {
                "task": world["task"],
                "table_z": world["table_z"],
                "ee_pos": world["telemetry"]["ee_pos"],
                "total_steps": world["total_steps"],
                "success": world["success"],
                "objects": world["objects"],
                "clusters": proj,
            }
            return {
                "content": [
                    {"type": "image", "data": ov_b64, "mimeType": "image/png"},
                    {"type": "image", "data": wr_b64, "mimeType": "image/png"},
                    {"type": "text", "text": json.dumps(meta)},
                ]
            }

        if name == "libero_tag_object":
            batch = args.get("tags")
            if isinstance(batch, list) and batch:
                results = [adapter.execute_skill("tag_object", item) for item in batch]
                return {"content": [{"type": "text", "text": json.dumps({"ok": all(r.get("ok") for r in results), "results": results})}]}
            res = adapter.execute_skill("tag_object", args)
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "libero_act":
            skill = str(args["skill"])
            sargs = dict(args.get("args") or {})
            res = adapter.execute_skill(skill, sargs)
            world = adapter.observe_world()
            res["official_check_success"] = world["success"]
            res["ee_pos"] = world["telemetry"]["ee_pos"]
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        raise ValueError(f"Unknown LIBERO MCP tool: {name!r}")

    def close(self) -> None:
        if self._adapter is not None:
            try:
                self._adapter.close()
            finally:
                self._adapter = None
