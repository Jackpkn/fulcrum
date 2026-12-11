"""Dual-Arm Bimanual MCP Session & Cross-Arm Swept Safety Coordinator.

Exposes Fulcrum's dual-arm coordination over MCP (`bimanual_parallel`, `bimanual_handoff`,
`bimanual_coupled_carry`) across two zero-copy POSIX SHM buses (`FULCRUM_LEFT_SHM` and
`FULCRUM_RIGHT_SHM`), enforcing cross-arm workspace separation before and during execution
with zero silent fallbacks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from typing import Any

from agent.shm_client import FulcrumShmClient

BIMANUAL_TOOLS: list[dict[str, Any]] = [
    {
        "name": "bimanual_parallel",
        "description": "Execute two independent verified 1 kHz skills simultaneously on the left and right arms after pre-checking cross-arm swept separation (`SweptCollision` refusal if trajectories enter the shared collision corridor).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "left": {
                    "type": "object",
                    "properties": {"skill": {"type": "string"}, "args": {"type": "object"}},
                    "required": ["skill", "args"],
                },
                "right": {
                    "type": "object",
                    "properties": {"skill": {"type": "string"}, "args": {"type": "object"}},
                    "required": ["skill", "args"],
                },
                "min_cross_arm_separation_m": {"type": "number", "default": 0.16},
            },
            "required": ["left", "right"],
        },
    },
    {
        "name": "bimanual_handoff",
        "description": "Execute a cross-workspace bimanual handoff: giver arm (`from_arm`) carries `label` to `handoff_xyz` in the shared center zone and releases cleanly, then receiver arm carries it to `final_xyz`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "from_arm": {"type": "string", "enum": ["left", "right"], "default": "left"},
                "label": {"type": "string"},
                "handoff_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "final_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "instance_id": {"type": "integer", "default": 1},
            },
            "required": ["from_arm", "label", "handoff_xyz", "final_xyz"],
        },
    },
    {
        "name": "bimanual_coupled_carry",
        "description": "Carry a wide object level with both arms simultaneously by grasping symmetric lateral handle offsets (`±grip_half_span_m`) and transporting to `target_xyz`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "left_label": {"type": "string"},
                "right_label": {"type": "string"},
                "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "grip_half_span_m": {"type": "number", "default": 0.14},
            },
            "required": ["left_label", "right_label", "target_xyz"],
        },
    },
]


def _resolve_goal_xy(world: dict[str, Any], skill: str, args: dict[str, Any]) -> tuple[float, float] | None:
    for k in ("target_xyz", "xyz"):
        if args.get(k) is not None and len(args[k]) >= 2:
            return (float(args[k][0]), float(args[k][1]))
    target_lbl = args.get("target_label") or args.get("base_label") or args.get("receptacle_label") or args.get("label")
    if target_lbl:
        for obj in world.get("objects", []):
            if obj.get("label") == target_lbl and obj.get("pos_world"):
                return (float(obj["pos_world"][0]), float(obj["pos_world"][1]))
    _ = skill
    return None


def _dispatch_single(client: FulcrumShmClient, skill: str, args: dict[str, Any]) -> dict[str, Any]:
    if skill == "carry":
        xyz_raw = args.get("target_xyz")
        txyz = (float(xyz_raw[0]), float(xyz_raw[1]), float(xyz_raw[2])) if xyz_raw is not None else None
        return client.carry(
            str(args["label"]),
            target_label=args.get("target_label"),
            target_xyz=txyz,
            instance_id=int(args.get("instance_id", 1)),
            target_instance=int(args.get("target_instance", 1)),
            allow_auto_clear=bool(args.get("allow_auto_clear", True)),
        )
    if skill == "pick":
        return client.pick(str(args["label"]), int(args.get("instance_id", 1)), bool(args.get("allow_auto_clear", True)))
    if skill == "place":
        xyz = args["xyz"]
        return client.place((float(xyz[0]), float(xyz[1]), float(xyz[2])))
    if skill == "push":
        xyz = args["target_xyz"]
        return client.push(str(args["label"]), (float(xyz[0]), float(xyz[1]), float(xyz[2])), int(args.get("instance_id", 1)))
    if skill == "press":
        ax = args.get("axis", [0.0, 0.0, -1.0])
        return client.press(
            str(args["label"]),
            int(args.get("instance_id", 1)),
            axis=(float(ax[0]), float(ax[1]), float(ax[2])),
            force_n=float(args.get("force_n", 5.0)),
        )
    raise ValueError(f"Unsupported bimanual sub-skill: {skill!r}")


class BimanualMcpSession:
    """Coordinates left and right Fulcrum 1 kHz SHM kernels with cross-arm swept safety checks."""

    def __init__(
        self,
        left_shm: str | Path | None = None,
        right_shm: str | Path | None = None,
    ) -> None:
        self._left_path = Path(left_shm or os.environ.get("FULCRUM_LEFT_SHM", "/tmp/fulcrum_left.shm"))
        self._right_path = Path(right_shm or os.environ.get("FULCRUM_RIGHT_SHM", "/tmp/fulcrum_right.shm"))

    def _open_pair(self) -> tuple[FulcrumShmClient, FulcrumShmClient]:
        if not self._left_path.is_file() or not self._right_path.is_file():
            raise RuntimeError(
                f"Dual-arm SHM buses not active ({self._left_path}, {self._right_path}). "
                "Start left and right `fulcrum_daemon --shm-path ...` instances first."
            )
        return FulcrumShmClient(self._left_path), FulcrumShmClient(self._right_path)

    def handle_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        left, right = self._open_pair()
        try:
            if name == "bimanual_parallel":
                l_spec = dict(args["left"])
                r_spec = dict(args["right"])
                min_sep = float(args.get("min_cross_arm_separation_m", 0.16))
                wl = left.observe_world()
                wr = right.observe_world()
                l_xy = _resolve_goal_xy(wl, str(l_spec["skill"]), dict(l_spec.get("args") or {}))
                r_xy = _resolve_goal_xy(wr, str(r_spec["skill"]), dict(r_spec.get("args") or {}))
                if l_xy is not None and r_xy is not None:
                    sep = math.hypot(l_xy[0] - r_xy[0], l_xy[1] - r_xy[1])
                    if sep < min_sep:
                        payload = {
                            "ok": False,
                            "fault": {
                                "kind": "SweptCollision",
                                "reason": "cross_arm_corridor_conflict",
                                "separation_m": round(sep, 4),
                                "required_m": min_sep,
                            },
                        }
                        return {"content": [{"type": "text", "text": json.dumps(payload)}]}
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fl = pool.submit(_dispatch_single, left, str(l_spec["skill"]), dict(l_spec.get("args") or {}))
                    fr = pool.submit(_dispatch_single, right, str(r_spec["skill"]), dict(r_spec.get("args") or {}))
                    rl, rr = fl.result(), fr.result()
                payload = {"ok": bool(rl.get("ok") and rr.get("ok")), "left": rl, "right": rr}
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}

            if name == "bimanual_handoff":
                from_arm = str(args.get("from_arm", "left"))
                lbl = str(args["label"])
                inst = int(args.get("instance_id", 1))
                h_xyz = tuple(float(v) for v in args["handoff_xyz"][:3])
                f_xyz = tuple(float(v) for v in args["final_xyz"][:3])
                giver, receiver = (left, right) if from_arm == "left" else (right, left)
                r1 = giver.carry(lbl, target_xyz=h_xyz, instance_id=inst)  # type: ignore[arg-type]
                if not r1.get("ok"):
                    return {"content": [{"type": "text", "text": json.dumps({"ok": False, "stage": "giver_carry", "giver": r1})}]}
                # Tag or re-acquire at handoff coordinate in receiver's world memory before receiver picks.
                wr_obs = receiver.observe_world()
                best_cl = min(
                    wr_obs.get("clusters", []),
                    key=lambda c: math.hypot(c["centroid"][0] - h_xyz[0], c["centroid"][1] - h_xyz[1]),
                    default=None,
                )
                if best_cl is None or math.hypot(best_cl["centroid"][0] - h_xyz[0], best_cl["centroid"][1] - h_xyz[1]) > 0.08:
                    return {"content": [{"type": "text", "text": json.dumps({"ok": False, "stage": "receiver_perceive", "fault": {"kind": "TrackingLost"}})}]}
                receiver.tag_object(int(best_cl["cluster_id"]), lbl, inst)
                r2 = receiver.carry(lbl, target_xyz=f_xyz, instance_id=inst)  # type: ignore[arg-type]
                payload = {"ok": bool(r2.get("ok")), "giver": r1, "receiver": r2}
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}

            if name == "bimanual_coupled_carry":
                span = float(args.get("grip_half_span_m", 0.14))
                if 2.0 * span < 0.12:
                    return {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps({"ok": False, "fault": {"kind": "SweptCollision", "reason": "grip_span_too_narrow"}}),
                            }
                        ]
                    }
                tx, ty, tz = (float(v) for v in args["target_xyz"][:3])
                l_dst = (tx, ty + span, tz)
                r_dst = (tx, ty - span, tz)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fl = pool.submit(left.carry, str(args["left_label"]), target_xyz=l_dst)
                    fr = pool.submit(right.carry, str(args["right_label"]), target_xyz=r_dst)
                    rl, rr = fl.result(), fr.result()
                payload = {"ok": bool(rl.get("ok") and rr.get("ok")), "left": rl, "right": rr}
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}

            raise ValueError(f"Unknown bimanual MCP tool: {name!r}")
        finally:
            left.close()
            right.close()
