"""Modular LIBERO MCP tool definitions and stateful session handler for Antigravity / Claude / Codex.

Keeps `agent/mcp_server.py` lean and SOLID: lazily boots a `LiberoAdapter` ONLY when a client calls
`libero_load`, returns live `384x384` Set-of-Mark `image/png` blocks via `libero_capture_view`,
and executes all verified physical skills (`tag_object`, `carry`, `insert`, `pick`, `place`,
`push`, `pull_articulated`, `press`) reporting LIBERO's official `env.check_success()`.
"""

from __future__ import annotations

import contextlib

from agent.telemetry.control import ControlTrace
import json
import sys
from typing import Any

LIBERO_TOOLS: list[dict[str, Any]] = [
    {
        "name": "libero_load",
        "description": "Load a real official LIBERO benchmark task (e.g. `libero_10` / LIBERO-Long task 0..9, `libero_spatial`, `libero_object`, `libero_goal`), optionally streaming an H.264 MP4 recording (`record_path`) and live desktop preview (`live_preview_path`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {"type": "string", "default": "libero_10"},
                "task_id": {"type": "integer", "default": 0},
                "init_state_idx": {"type": "integer", "default": 0},
                "record_path": {"type": "string", "description": "Optional MP4 output path (e.g. /Users/pawankumar/Projects/fulcrum/videos/libero_task_0.mp4)."},
                "record_stride": {"type": "integer", "default": 1, "description": "Steps per captured frame (default 1 = full 20 FPS 1.0x real-time)."},
                "live_preview_path": {"type": "string", "default": "/tmp/fulcrum_libero_live.jpg"},
            },
        },
    },
    {
        "name": "libero_capture_view",
        "description": "Capture live `384x384` calibrated RGB images (`agentview` with Set-of-Mark `[1],[2],...` badges + pixel coordinate ruler + `robot0_eye_in_hand` wrist view) and 3D cluster geometry from the loaded LIBERO scene. Optionally pass `query_uv` (`[[u, v], ...]`) to unproject any visual pixels into exact calibrated 3D world coordinates via Eq. (7) depth!",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_uv": {
                    "type": "array",
                    "description": "Optional list of [u, v] pixels in agentview (0..383) to unproject via calibrated depth to exact 3D world [x, y, z].",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                },
            },
        },
    },
    {
        "name": "libero_tag_object",
        "description": "Bind a semantic label to one or more depth-discovered LIBERO clusters (`cluster_id`), or pass `box_uv: [u0, v0, u1, v1]` in `agentview` pixels to segment a 2D VLM bounding box directly into a 3D OBB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "integer"},
                "box_uv": {
                    "type": "array",
                    "description": "Optional [u0, v0, u1, v1] 2D pixel box in agentview (0..384) when localizing an unbadged or touching object.",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "label": {"type": "string"},
                "is_container": {"type": "boolean", "default": False},
                "tags": {
                    "type": "array",
                    "description": "Optional batch list of {cluster_id|box_uv, label, is_container} to tag multiple objects in one call.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cluster_id": {"type": "integer"},
                            "box_uv": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                            "label": {"type": "string"},
                            "is_container": {"type": "boolean", "default": False},
                        },
                        "required": ["label"],
                    },
                },
            },
        },
    },
    {
        "name": "libero_act",
        "description": "Execute a verified Fulcrum skill (`carry`, `insert`, `pick`, `place`, `push`, `pull_articulated`, `press`, `twist`, `execute_plan`, or `save_video`) in the active LIBERO environment and return official `env.check_success()` + live 3D `containment`. `push`/`pull_articulated` are judged by the depth-measured displacement of the object face (`object_moved_m`), not EE travel; `push` accepts `tilt_deg` (fingers lead along the push) when a structure sits just above the pushed face, e.g. closing a lower drawer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "enum": ["carry", "insert", "pick", "place", "push", "pull_articulated", "press", "twist", "execute_plan", "save_video"],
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
        self.trace = ControlTrace()
        self._adapter: Any = None
        self.motion = None
        self.current_observation = None

    def _require(self) -> Any:
        if self._adapter is None:
            raise RuntimeError("No LIBERO task loaded. Call `libero_load(suite='libero_10', task_id=...)` first.")
        return self._adapter

    def handle_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        with self.trace.tool(name, args.get("skill")), contextlib.redirect_stdout(sys.stderr):
            return self._handle_tool_inner(name, args)

    def _handle_tool_inner(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "libero_load":
            from agent.platforms.libero_adapter import LiberoAdapter

            prev_video = self._adapter.save_video() if self._adapter is not None else None
            self.close()
            self._adapter = LiberoAdapter(
                suite_name=str(args.get("suite", "libero_10")),
                task_id=int(args.get("task_id", 0)),
                init_state_idx=int(args.get("init_state_idx", 0)),
                record_path=args.get("record_path"),
                live_preview_path=args.get("live_preview_path", "/tmp/fulcrum_libero_live.jpg"),
                record_stride=int(args.get("record_stride", 1)),
            )
            world = self._adapter.observe_world()
            if prev_video and prev_video.get("exists"):
                world["previous_video"] = prev_video
            return {"content": [{"type": "text", "text": json.dumps(world)}]}

        adapter = self._require()
        if name == "libero_capture_view":
            world = self.current_observation if self.current_observation is not None else adapter.observe_world()
            self.current_observation = None
            ov_b64, wr_b64, proj = adapter.render_som_views_b64()
            meta: dict[str, Any] = {
                "task": world["task"],
                "table_z": world["table_z"],
                "ee_pos": world["telemetry"]["ee_pos"],
                "ee_yaw_rad": world["telemetry"].get("ee_yaw_rad", 0.0),
                "total_steps": world["total_steps"],
                "success": world["success"],
                "gripper_state": world.get("gripper_state"),
                "containment": world.get("containment", []),
                "readouts": world.get("readouts", []),
                "objects": world["objects"],
                "clusters": proj,
            }
            if args.get("query_uv"):
                meta["queried_3d"] = adapter.query_pixels_3d(args["query_uv"])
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
            if skill == "save_video":
                info = adapter.save_video()
                return {"content": [{"type": "text", "text": json.dumps({"ok": True, "video": info})}]}
            if skill == "execute_plan":
                tag_results = [adapter.execute_skill("tag_object", item) for item in (sargs.get("tags") or [])]
                step_results: list[dict[str, Any]] = []
                all_ok = all(r.get("ok") for r in tag_results)
                for step in (sargs.get("steps") or []) if all_ok else []:
                    st_skill = str(step.get("skill") or step.get("do") or "")
                    st_args = dict(step.get("args") or {})
                    r = adapter.execute_skill(st_skill, st_args)
                    step_results.append({"skill": st_skill, **r})
                    if not r.get("ok"):
                        all_ok = False
                        break
                    if adapter.check_success():
                        break
                world = adapter.observe_world()
                payload: dict[str, Any] = {
                    "ok": all_ok,
                    "tags": tag_results,
                    "steps_executed": step_results,
                    "official_check_success": world["success"],
                    "total_steps": world["total_steps"],
                    "gripper_state": world.get("gripper_state"),
                    "containment": world.get("containment", []),
                }
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}
            if self.motion is not None:
                res = dict(self.motion.execute(skill, sargs))
                # The in-process orchestrator captures after every action.
                # Keep benchmark rewards out of its motion reports.
                return {"content": [{"type":"text","text":json.dumps(res,default=str)}]}
            res = adapter.execute_skill(skill, sargs)
            world = adapter.observe_world()
            res["official_check_success"] = world["success"]
            res["ee_pos"] = world["telemetry"]["ee_pos"]
            res["jaw_width_m"] = world["telemetry"].get("jaw_width_m")
            auditor = getattr(adapter, "contact_auditor", None)
            if auditor is not None:
                res["episode_contact_flags"] = auditor.summary_dicts()
            res["gripper_state"] = world.get("gripper_state")
            res["containment"] = world.get("containment", [])
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        raise ValueError(f"Unknown LIBERO MCP tool: {name!r}")

    def close(self) -> None:
        self.motion = None
        self.current_observation = None
        if self._adapter is not None:
            try:
                self._adapter.close()
            finally:
                self._adapter = None
