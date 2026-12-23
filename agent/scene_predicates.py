"""Pure-geometry 3D scene predicates (`CONTAINMENT`, `GRIPPER_STATE`, volumetric readouts)
and compact stateless planner snapshot formatting shared across all Fulcrum platform adapters.

Zero ground-truth peeking: derives every spatial predicate strictly from live System 2
`ObjectSlot` / depth-cluster geometry and robot proprioception.
"""

from __future__ import annotations

import math
from typing import Any


def pose_known(obj: dict[str, Any]) -> bool:
    """Its current place is measured: seen alone, or its own pixels show that it stayed (`Unmoved`).

    Enough to aim at it or push it. Grasping needs a clear view, since what touches it may rest on it."""
    return obj.get("visibility", "Visible") == "Visible" or bool(obj.get("unmoved"))


def _major_yaw_deg(quat_wxyz: list[float], half_extents: list[float]) -> float:
    if len(quat_wxyz) != 4:
        return 0.0
    w, x, y, z = [float(v) for v in quat_wxyz]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    if len(half_extents) >= 2 and float(half_extents[1]) > float(half_extents[0]) + 1e-4:
        yaw += 0.5 * math.pi
    deg = math.degrees(yaw) % 180.0
    return round(deg, 1)


def enrich_object_readout(obj: dict[str, Any], table_z: float) -> dict[str, Any]:
    """Compute crisp volumetric dimensions (`top_z`, `bottom_z`, major/minor mm, yaw deg)."""
    raw_pos = obj.get("pos_world") if obj.get("pos_world") is not None else obj.get("centroid")
    raw_he = obj.get("half_extents")
    if raw_pos is None or raw_he is None or len(raw_pos) < 3 or len(raw_he) < 3:
        raise ValueError(f"Object missing measured 3D geometry (pos/half_extents): {obj!r}")
    pos = [float(v) for v in raw_pos[:3]]
    he = [float(v) for v in raw_he[:3]]
    quat = [float(v) for v in obj.get("quat_world", [1.0, 0.0, 0.0, 0.0])]
    major_m = max(he[0], he[1])
    minor_m = min(he[0], he[1])
    top_z = pos[2] + he[2]
    bottom_z = max(table_z, pos[2] - he[2])
    return {
        "label": str(obj.get("label", f"cluster_{obj.get('cluster_id', 0)}")),
        "track_id": int(obj.get("track_id", 0)),
        "visibility": obj.get("visibility", "Visible"),
        "centroid": [round(v, 4) for v in pos],
        "top_z": round(top_z, 4),
        "bottom_z": round(bottom_z, 4),
        "height_mm": round(2000.0 * he[2], 1),
        "extent_major_mm": round(2000.0 * major_m, 1),
        "extent_minor_mm": round(2000.0 * minor_m, 1),
        "major_axis_yaw_deg": _major_yaw_deg(quat, he),
        "is_container": bool(obj.get("is_container", False)),
    }


def compute_containment_relations(
    objects: list[dict[str, Any]],
    table_z: float = 0.0,
) -> list[dict[str, Any]]:
    """Infer 3D geometric `INSIDE` / `ON` / `BESIDE` / `ON_TABLE` predicates from tracked OBBs."""
    relations: list[dict[str, Any]] = []
    if not objects:
        return relations

    for i, obj in enumerate(objects):
        lbl = str(obj.get("label", f"obj_{i}"))
        if obj.get("visibility") == "HeldByGripper":
            relations.append({"subject": lbl, "relation": "HELD", "target": "gripper", "text": f"{lbl} is HELD by gripper"})
            continue

        if obj.get("visibility", "Visible") != "Visible":
            continue
        raw_p = obj.get("pos_world")
        raw_he = obj.get("half_extents")
        if raw_p is None or raw_he is None or len(raw_p) < 3 or len(raw_he) < 3:
            continue
        p = [float(v) for v in raw_p[:3]]
        he = [float(v) for v in raw_he[:3]]
        obj_bot = p[2] - he[2]
        placed_rel: dict[str, Any] | None = None

        for j, other in enumerate(objects):
            if i == j or other.get("visibility", "Visible") != "Visible":
                continue
            raw_op = other.get("pos_world")
            raw_ohe = other.get("half_extents")
            if raw_op is None or raw_ohe is None or len(raw_op) < 3 or len(raw_ohe) < 3:
                continue
            olbl = str(other.get("label", f"obj_{j}"))
            op = [float(v) for v in raw_op[:3]]
            ohe = [float(v) for v in raw_ohe[:3]]
            dx = abs(p[0] - op[0])
            dy = abs(p[1] - op[1])
            other_rad_x = ohe[0] + 0.015
            other_rad_y = ohe[1] + 0.015
            if dx <= other_rad_x and dy <= other_rad_y:
                other_top = op[2] + ohe[2]
                other_bot = op[2] - ohe[2]
                if bool(other.get("is_container", False)) and ohe[2] >= 0.020:
                    if obj_bot >= other_bot - 0.015 and p[2] <= other_top + 0.045:
                        placed_rel = {
                            "subject": lbl,
                            "relation": "INSIDE",
                            "target": olbl,
                            "text": f"{lbl} at ({p[0]:.3f}, {p[1]:.3f}) is INSIDE {olbl}",
                        }
                        break
                if abs(obj_bot - other_top) <= 0.038 and p[2] > op[2] + 0.008:
                    placed_rel = {
                        "subject": lbl,
                        "relation": "ON",
                        "target": olbl,
                        "text": f"{lbl} at ({p[0]:.3f}, {p[1]:.3f}) is ON {olbl}",
                    }
                    break

        if placed_rel is not None:
            relations.append(placed_rel)
            continue

        # Also annotate closest horizontal reference within 22 cm for spatial placement verification.
        nearest_desc = ""
        best_d = 0.22
        for j, other in enumerate(objects):
            if i == j or other.get("visibility", "Visible") != "Visible" or other.get("pos_world") is None:
                continue
            op = [float(v) for v in other["pos_world"][:3]]
            dx = p[0] - op[0]
            dy = p[1] - op[1]
            d = math.hypot(dx, dy)
            if 0.03 < d < best_d:
                best_d = d
                if abs(dy) >= abs(dx):
                    side = "right_of" if dy > 0 else "left_of"
                else:
                    side = "in_front_of" if dx > 0 else "behind"
                nearest_desc = f" ({side} {other.get('label', f'obj_{j}')}, d={d*100:.1f}cm)"

        relations.append(
            {
                "subject": lbl,
                "relation": "ON_TABLE",
                "target": "table",
                "text": f"{lbl} at ({p[0]:.3f}, {p[1]:.3f}) is ON_TABLE{nearest_desc}",
            }
        )
    return relations


def compute_gripper_summary(world: dict[str, Any]) -> dict[str, Any]:
    """Summarize live gripper holding state from telemetry + tracked object slots."""
    tel = world.get("telemetry") or {}
    held_labels = [
        str(o.get("label", ""))
        for o in world.get("objects", [])
        if o.get("visibility") == "HeldByGripper"
    ]
    jaw_m = tel.get("jaw_width_m")
    closed = bool(tel.get("gripper_closed", False))
    if held_labels:
        jaw_txt = f", jaw={float(jaw_m)*1000:.1f}mm" if jaw_m is not None else ""
        return {"holding": True, "held_label": held_labels[0], "text": f"HOLDING {held_labels[0]}{jaw_txt}"}
    if closed:
        if jaw_m is not None:
            jaw_f = float(jaw_m)
            if jaw_f > 0.0025:
                return {"holding": True, "held_label": None, "text": f"HOLDING (jaw={jaw_f*1000:.1f}mm)"}
            return {"holding": False, "held_label": None, "text": f"EMPTY / CLOSED ({jaw_f*1000:.1f}mm)"}
        return {"holding": False, "held_label": None, "text": "CLOSED (unverified jaw width)"}
    jaw_txt = f" ({float(jaw_m)*1000:.1f}mm)" if jaw_m is not None else ""
    return {"holding": False, "held_label": None, "text": f"EMPTY / OPEN{jaw_txt}"}


SUPPORT_RELATIONS = ("INSIDE", "ON")


SIDE_AXES = {"right_of": (0.0, 1.0), "left_of": (0.0, -1.0), "in_front_of": (1.0, 0.0), "behind": (-1.0, 0.0)}


def _extent_along(obj: dict[str, Any], d: tuple[float, float]) -> float:
    """Half-length of the object's oriented footprint along horizontal unit direction `d`."""
    w, _, _, z = (float(v) for v in (obj.get("quat_world") or [1.0, 0.0, 0.0, 0.0])[:4])
    yaw = 2.0 * math.atan2(z, w)
    c, s = math.cos(yaw), math.sin(yaw)
    he = [float(v) for v in obj["half_extents"][:2]]
    return abs(d[0] * c + d[1] * s) * he[0] + abs(-d[0] * s + d[1] * c) * he[1]


def _side_relation(subj: dict[str, Any], tgt: dict[str, Any], rel: str) -> tuple[bool, str]:
    """`subj` is beside `tgt` on side `rel`: past its footprint on that side, aligned with it across, and no
    farther from it than the subject's own half-length (adjacent, not merely somewhere in that half-plane)."""
    d = SIDE_AXES[rel]
    perp = (-d[1], d[0])
    off = [float(subj["pos_world"][i]) - float(tgt["pos_world"][i]) for i in range(2)]
    along, across = off[0] * d[0] + off[1] * d[1], off[0] * perp[0] + off[1] * perp[1]
    ext_s, ext_t = _extent_along(subj, d), _extent_along(tgt, d)
    gap = along - ext_t - ext_s
    aligned = abs(across) <= _extent_along(subj, perp) + _extent_along(tgt, perp)
    ok = along > ext_t and aligned and gap <= ext_s
    return ok, f"along {along * 100:.1f}cm gap {gap * 100:.1f}cm across {across * 100:.1f}cm"


def evaluate_goal_ledger(items: list[dict[str, Any]], world: dict[str, Any]) -> list[dict[str, Any]]:
    """Check each declared goal relation against perceived geometry: `met`, `unmet` or `unverifiable`.

    INSIDE and ON both mean "rests supported by the target" (perception can only tell support, and a
    plate that reads INSIDE vs ON is the same physical fact). Side relations are read from centroids.
    Relations perception cannot observe (`STATE`, e.g. a stove knob) are `unverifiable` and never block."""
    ew = world if "containment" in world else enrich_world_state(world)
    objs = {str(o.get("label")): o for o in ew.get("objects", [])}
    support = {(r["subject"], r["target"]): r["relation"] for r in ew["containment"] if r["relation"] in SUPPORT_RELATIONS}
    held = {r["subject"] for r in ew["containment"] if r["relation"] == "HELD"}
    out = []
    for item in items:
        subj, rel, tgt = str(item.get("subject", "")), str(item.get("relation", "")), str(item.get("target", ""))
        text = f"{subj} {rel} {tgt}"
        if rel not in SUPPORT_RELATIONS and rel not in SIDE_AXES:
            out.append({"text": text, "status": "unverifiable", "evidence": "not observable by perception"})
            continue
        missing = [lbl for lbl in (subj, tgt) if lbl not in objs]
        if missing:
            out.append({"text": text, "status": "unmet", "evidence": f"{', '.join(missing)} not tracked (tag it)"})
            continue
        if subj in held:
            out.append({"text": text, "status": "unmet", "evidence": f"{subj} still held"})
            continue
        hidden = [lbl for lbl in (subj, tgt) if objs[lbl].get("visibility", "Visible") != "Visible"]
        if hidden:
            out.append({"text": text, "status": "unmet", "evidence": f"{', '.join(hidden)} not visible"})
            continue
        if rel in SUPPORT_RELATIONS:
            seen = support.get((subj, tgt))
            status = "met" if seen else "unmet"
            evidence = f"perceived {subj} {seen} {tgt}" if seen else f"{subj} not resting in/on {tgt}"
        else:
            ok, geom = _side_relation(objs[subj], objs[tgt], rel)
            status = "met" if ok else "unmet"
            evidence = f"{subj} vs {tgt}: {geom}"
        out.append({"text": text, "status": status, "evidence": evidence})
    return out


def enrich_world_state(world: dict[str, Any]) -> dict[str, Any]:
    """Attach computed `containment`, `gripper_state`, and volumetric `readouts` non-destructively."""
    table_z = float(world.get("table_z", 0.0))
    objs = world.get("objects", [])
    enriched = dict(world)
    enriched["gripper_state"] = compute_gripper_summary(world)
    enriched["containment"] = compute_containment_relations(objs, table_z=table_z)
    # A last-seen location inside a drawer is useful for search only.
    if any(o.get("visibility") == "Occluded" for o in objs):
        hidden = [dict(o, visibility="Visible") for o in objs if o.get("visibility") == "Occluded"]
        containers = [o for o in objs if o.get("is_container") and o.get("visibility", "Visible") == "Visible"]
        enriched["remembered_containment"] = [
            r for obj in hidden for r in compute_containment_relations([obj, *containers], table_z)
            if r["subject"] == obj.get("label") and r["relation"] == "INSIDE"
        ]
    enriched["readouts"] = [enrich_object_readout(o, table_z=table_z) for o in objs]
    return enriched


def format_stateless_snapshot(
    world: dict[str, Any],
    *,
    goal: str,
    active_op: dict[str, Any] | None = None,
    queued_ops: list[dict[str, Any]] | None = None,
    recent_reports: list[str] | None = None,
    step_budget_remaining: int | None = None,
    goal_ledger: list[dict[str, Any]] | None = None,
    budget: str | None = None,
) -> str:
    """Build a compact ARP-style stateless planner prompt (zero accumulating chat history)."""
    ew = enrich_world_state(world)
    tel = ew.get("telemetry") or {}
    lines = [
        f"TASK: {goal}",
        f"TABLE_Z: {ew.get('table_z', 0.0):.4f} m | STEPS: {ew.get('total_steps', 0)}"
        + (f" | REMAINING: {step_budget_remaining}" if step_budget_remaining is not None else ""),
        f"EE: pos={tel.get('ee_pos')} yaw={tel.get('ee_yaw_rad', 0.0)} | GRIPPER: {ew['gripper_state']['text']}",
    ]
    if ew["readouts"]:
        lines.append("TRACKED OBJECTS (volumetric 3D):")
        for r in ew["readouts"]:
            tid = f" track#{r['track_id']}" if r["track_id"] else ""
            if r["visibility"] != "Visible":
                lines.append(f"  - {r['label']}{tid}: {r['visibility']} (no current visual pose)")
                continue
            lines.append(
                f"  - {r['label']}{tid}: c={r['centroid']} top_z={r['top_z']} "
                f"size={r['extent_major_mm']}x{r['extent_minor_mm']}x{r['height_mm']}mm "
                f"yaw={r['major_axis_yaw_deg']}deg container={r['is_container']}"
            )
    untagged = [c for c in ew.get("clusters", []) if not c.get("tagged_label")]
    if untagged:
        lines.append("UNTAGGED 3D CLUSTERS:")
        for c in untagged:
            lines.append(
                f"  - [{c['cluster_id']}] uv={c.get('pixel_uv')} c={c['centroid']} he={c['half_extents']}"
            )
    if ew["containment"]:
        lines.append("CONTAINMENT (3D geometric verification):")
        for rel in ew["containment"]:
            lines.append(f"  - {rel['text']}")
    ep_mem = ew.get("episodic_memory")
    if isinstance(ep_mem, dict) and ep_mem.get("lines"):
        lines.append("EPISODIC MEMORY (object permanence & event history):")
        for eline in ep_mem["lines"]:
            lines.append(f"  - {eline}")
    if goal_ledger:
        lines.append("GOAL LEDGER (harness-verified from perception; `done` is refused while any [ ] remains):")
        for e in goal_ledger:
            mark = {"met": "[x]", "unmet": "[ ]"}.get(e["status"], "[?]")
            lines.append(f"  - {mark} {e['text']} ({e['evidence']})")
    if budget:
        lines.append(f"BUDGET: {budget}")
    if active_op or queued_ops:
        lines.append(f"PLAN STATE: active={active_op} | queued={queued_ops or []}")
    if recent_reports:
        lines.append("EXECUTOR REPORTS (latest last):")
        for rep in recent_reports[-6:]:
            lines.append(f"  - {rep}")
    return "\n".join(lines)
