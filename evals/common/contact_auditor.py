"""Per-Step Whitelisted MuJoCo Whole-Arm & Payload Contact Auditor.

Audits `sim.data.contact[:sim.data.ncon]` on every physics step so any unintended brush or
collision by `link1..link7`, the wrist/palm housing (`gripper0_hand_collision`), the fingers,
or a carried payload against non-target objects is immediately recorded with exact link name,
obstacle ID, and 3D contact elevation.

Explicit Whitelist:
  1. `(gripper_fingers / palm_crotch, active_target_object)` while grasping/holding `active_target`.
  2. `(active_target_object, support_surface)` — table or designated receptacle stack.
  3. `(resting_scene_object, table_surface)` and contacts among items already inside the receptacle.
  4. `(gripper_fingers, table_surface)` strictly during `scoop_slide`, `grasp_close`, or `touchdown`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True)
class ContactViolation:
    step: int
    phase: str
    robot_or_payload_part: str
    obstacle_name: str
    contact_xyz: tuple[float, float, float]


class PerStepContactAuditor:
    """Zero-fallback per-step `sim.data.contact` auditor for MuJoCo / robosuite scenes."""

    def __init__(self, sim: Any, grip_site_id: int, object_root_bodies: dict[str, str]) -> None:
        self._sim = sim
        m = getattr(sim.model, "_model", sim.model)
        self._mj_model = m

        ee_body = int(m.site_bodyid[grip_site_id])
        chain: list[int] = []
        cur = ee_body
        while cur > 0:
            chain.append(cur)
            cur = int(m.body_parentid[cur])
        chain.reverse()

        finger_bodies: set[int] = set()
        changed = True
        seed_children = {ee_body}
        while changed:
            changed = False
            for bid in range(1, m.nbody):
                if bid not in seed_children and int(m.body_parentid[bid]) in seed_children:
                    seed_children.add(bid)
                    finger_bodies.add(bid)
                    changed = True

        geom_chain = [b for b in chain if int(m.body_geomnum[b]) > 0]
        palm_bodies = {ee_body}
        if geom_chain:
            palm_bodies.add(geom_chain[-1])
        arm_bodies = set(chain) - palm_bodies

        # Map every body ID belonging to each spawned YCB object (including child `"object"` bodies).
        obj_body_map: dict[int, str] = {}
        for logical_name, root_body_name in object_root_bodies.items():
            rb_id = int(sim.model.body_name2id(root_body_name))
            if rb_id >= 0:
                obj_body_map[rb_id] = logical_name
        changed = True
        while changed:
            changed = False
            for bid in range(1, m.nbody):
                pbid = int(m.body_parentid[bid])
                if bid not in obj_body_map and pbid in obj_body_map:
                    obj_body_map[bid] = obj_body_map[pbid]
                    changed = True

        self._geom_role: dict[int, tuple[str, str]] = {}
        self._obj_geom_ids: dict[str, list[int]] = {k: [] for k in object_root_bodies}
        for gid in range(m.ngeom):
            bid = int(m.geom_bodyid[gid])
            gname = str(sim.model.geom_id2name(gid) or f"geom_{gid}")
            bname = str(sim.model.body_id2name(bid) or f"body_{bid}")
            if bid in obj_body_map:
                oname = obj_body_map[bid]
                self._geom_role[gid] = ("object", oname)
                self._obj_geom_ids.setdefault(oname, []).append(gid)
            elif bid in finger_bodies:
                self._geom_role[gid] = ("finger", gname)
            elif bid in palm_bodies:
                self._geom_role[gid] = ("wrist_palm", gname)
            elif bid in arm_bodies:
                self._geom_role[gid] = ("arm_link", gname)
            elif "table" in gname.lower() or "table" in bname.lower() or bid == 0:
                self._geom_role[gid] = ("table", gname)
            elif "robot" in gname.lower() or "mount" in gname.lower() or "base" in bname.lower():
                self._geom_role[gid] = ("robot_base", gname)
            else:
                self._geom_role[gid] = ("env", gname)

        self._active_target: str | None = None
        self._active_supports: set[str] = set()
        self._settled_stack_members: set[str] = set()
        self._phase: str = "idle"
        self._baseline_object_pairs: set[frozenset[str]] = set()
        self._violations: list[ContactViolation] = []
        self._seen_keys: set[tuple[str, str, str]] = set()

    def reset(self, base_support_names: set[str] | None = None) -> None:
        self._active_target = None
        self._active_supports = set(base_support_names or set())
        self._settled_stack_members = set(base_support_names or set())
        self._phase = "idle"
        self._baseline_object_pairs.clear()
        self._violations.clear()
        self._seen_keys.clear()

    def snapshot_baseline_contacts(self) -> None:
        """Whitelist object-to-object pairs already touching at rest after episode reset."""
        d = getattr(self._sim.data, "_data", self._sim.data)
        self._baseline_object_pairs.clear()
        for i in range(int(d.ncon)):
            con = d.contact[i]
            if float(con.dist) > 0.001:
                continue
            k1, n1 = self._geom_role.get(int(con.geom1), ("env", ""))
            k2, n2 = self._geom_role.get(int(con.geom2), ("env", ""))
            if k1 == "object" and k2 == "object" and n1 != n2:
                self._baseline_object_pairs.add(frozenset((n1, n2)))

    def resolve_physical_object(
        self,
        tag_label: str | None,
        xyz: Sequence[float] | None = None,
        max_dist_m: float = 0.14,
    ) -> str | None:
        """Bind an arbitrary VLM/RGB-D tag name to its physical MuJoCo object via live 3D proximity."""
        if tag_label is None and xyz is None:
            return None
        if xyz is not None and len(xyz) >= 2:
            d = getattr(self._sim.data, "_data", self._sim.data)
            tx, ty = float(xyz[0]), float(xyz[1])
            tz = float(xyz[2]) if len(xyz) >= 3 else None
            best_name: str | None = None
            best_score = max_dist_m
            for oname, gids in self._obj_geom_ids.items():
                if not gids:
                    continue
                gx = sum(float(d.geom_xpos[g][0]) for g in gids) / len(gids)
                gy = sum(float(d.geom_xpos[g][1]) for g in gids) / len(gids)
                gz = sum(float(d.geom_xpos[g][2]) for g in gids) / len(gids)
                d_xy = math.hypot(gx - tx, gy - ty)
                score = d_xy + (0.25 * abs(gz - tz) if tz is not None else 0.0)
                if d_xy <= max_dist_m and score < best_score:
                    best_score = score
                    best_name = oname
            if best_name is not None:
                return best_name
        if tag_label is not None and tag_label in self._obj_geom_ids:
            return tag_label
        return tag_label

    def set_context(
        self,
        *,
        active_target: str | None,
        active_supports: set[str] | None = None,
        phase: str = "transit",
    ) -> None:
        self._active_target = active_target
        if active_supports is not None:
            self._active_supports = set(active_supports)
        self._phase = phase
        if active_target is not None and phase in ("grasp_close", "carry"):
            self._baseline_object_pairs = {
                pair for pair in self._baseline_object_pairs if active_target not in pair
            }

    def mark_settled_in_stack(self, item_name: str) -> None:
        self._settled_stack_members.add(item_name)
        self._active_supports.add(item_name)

    @property
    def violations(self) -> list[ContactViolation]:
        return list(self._violations)

    @property
    def unintended_contact_count(self) -> int:
        return len(self._violations)

    def audit_step(self, step_idx: int) -> list[ContactViolation]:
        """Inspect all active contacts at `step_idx` and record any non-whitelisted collision."""
        d = getattr(self._sim.data, "_data", self._sim.data)
        ncon = int(d.ncon)
        new_violations: list[ContactViolation] = []
        allow_finger_table = self._phase in ("scoop_slide", "grasp_close", "touchdown")

        for i in range(ncon):
            con = d.contact[i]
            # Ignore speculative non-penetrating broadphase margin contacts (`dist > 0.5 mm`).
            if float(con.dist) > 0.0005:
                continue
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            k1, n1 = self._geom_role.get(g1, ("env", f"geom_{g1}"))
            k2, n2 = self._geom_role.get(g2, ("env", f"geom_{g2}"))
            kinds = {k1, k2}

            # 1. Internal robot self-contacts or static base-to-table mount contacts.
            if kinds <= {"arm_link", "wrist_palm", "finger", "robot_base"}:
                continue
            if kinds == {"robot_base", "table"} or kinds <= {"table", "env"}:
                continue

            # 2. Any object resting on the table surface.
            if kinds == {"object", "table"}:
                continue

            # 3. Object-to-object contact: allowed only when one is `active_target` touching an
            #    `active_support` / stack member, OR both are settled members of the target stack.
            if k1 == "object" and k2 == "object":
                if n1 == n2:
                    continue
                if frozenset((n1, n2)) in self._baseline_object_pairs:
                    continue
                allowed_stack = self._active_supports | self._settled_stack_members
                if (n1 == self._active_target and n2 in allowed_stack) or (
                    n2 == self._active_target and n1 in allowed_stack
                ):
                    continue
                if n1 in self._settled_stack_members and n2 in self._settled_stack_members:
                    continue
                culprit = f"payload:{self._active_target}" if self._active_target in (n1, n2) else f"object:{n1}"
                other = n2 if self._active_target == n1 or culprit.endswith(n1) else n1
                self._record(step_idx, culprit, other, con.pos, new_violations)
                continue

            # 4. Finger-to-table contact: allowed strictly during bevel scoop / grasp / touchdown.
            if kinds == {"finger", "table"}:
                if allow_finger_table:
                    continue
                f_part = n1 if k1 == "finger" else n2
                self._record(step_idx, f_part, "table_surface", con.pos, new_violations)
                continue

            # 5. Upper arm / wrist housing touching the table is always a collision violation.
            if "table" in kinds and ("arm_link" in kinds or "wrist_palm" in kinds):
                r_part = n1 if k1 in ("arm_link", "wrist_palm") else n2
                self._record(step_idx, r_part, "table_surface", con.pos, new_violations)
                continue

            # 6. Robot part <-> scene object contact:
            if "object" in kinds and (kinds & {"finger", "wrist_palm", "arm_link", "robot_base"}):
                obj_name = n1 if k1 == "object" else n2
                r_kind, r_part = (k2, n2) if k1 == "object" else (k1, n1)
                # Whitelist: fingers (or inner palm backstop during bevel scoop/carry) touching `active_target`,
                # plus fingers touching settled receptacle members strictly during touchdown/retract release.
                allowed_stack = self._active_supports | self._settled_stack_members
                if obj_name == self._active_target and r_kind == "finger":
                    continue
                if (
                    r_kind == "finger"
                    and obj_name in allowed_stack
                    and self._phase in ("touchdown", "retract")
                ):
                    continue
                if (
                    obj_name == self._active_target
                    and r_kind == "wrist_palm"
                    and self._phase in ("scoop_slide", "grasp_close", "carry", "touchdown", "retract")
                ):
                    continue
                self._record(step_idx, r_part, obj_name, con.pos, new_violations)

        return new_violations

    def _record(
        self,
        step_idx: int,
        part: str,
        obstacle: str,
        pos_raw: Any,
        sink: list[ContactViolation],
    ) -> None:
        key = (self._phase, part, obstacle)
        if key in self._seen_keys:
            return
        self._seen_keys.add(key)
        xyz = (round(float(pos_raw[0]), 4), round(float(pos_raw[1]), 4), round(float(pos_raw[2]), 4))
        v = ContactViolation(
            step=int(step_idx),
            phase=self._phase,
            robot_or_payload_part=part,
            obstacle_name=obstacle,
            contact_xyz=xyz,
        )
        self._violations.append(v)
        sink.append(v)

    def summary_dicts(self) -> list[dict[str, Any]]:
        return [
            {
                "step": v.step,
                "phase": v.phase,
                "part": v.robot_or_payload_part,
                "obstacle": v.obstacle_name,
                "xyz": list(v.contact_xyz),
            }
            for v in self._violations
        ]
