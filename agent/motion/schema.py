"""Allowed planner vocabulary, argument validation and prompt."""
import math

GUIDE = """
When tagging by cluster_id also supply confirm_box=[left,top,right,bottom] from the
image independently of the badge. A conflicting projection requires a fresh decision.
If a transfer was blocked before release and HOLDING still names its payload,
use resume_place with the held label, visible target_label and revised via.
Never relabel the payload. One attempt only. Return done if recovery is infeasible.
Use handling="fragile" on delicate carries. Relocate obstructions with relocate(label,surface_uv) only on clear observed support.
Motion mode supersedes the examples above. Return strict JSON only. Tag all relevant objects on the first view.
Plan motion for each carry or insert. Use named objects, no start_xyz. Add "via" inside args:
up to 3 ordered [fraction, lateral_m, extra_height_m] points during transfer.
Fraction .1-.9 is progress from grasp toward destination. Positive lateral is left
looking along travel in world XY, range -.14 to .14. Height 0 to .08 above automatic hover.
Use [[0.5,0,0]] for a straight path or plan a detour if cluttered.
Optional grasp_uv [u,v] on a clearly visible grasp surface (first operation only).
Omit if unsure. Use approach_dir only for horizontal entry, instead of via.
For a novel route you may first use preview with label,target_label,via alone.
Next image shows projected hypothetical hover paths. Cyan is yours, alternatives are yellow.
inspect with label alone changes wrist viewpoint and requests a new plan. No motion on hidden objects.
pinch_pull with label,target_xyz,force_limit_n (2..20) is for a visible fabric ridge only, displacement <=0.12 m.
When TWO independent objects are needed, tag BOTH now and issue just the first carry
with top-level "more":true. A second call will plan the remaining movement during the first.
If PLAN STATE shows an active operation, assume it succeeds. Return only the continuation,
using already tagged names, no new tags, no image pixels, no done. Otherwise prefer full
ordered programs with "more":false. Do not duplicate a failed motion without changing strategy.
"""

FIELDS = {
    "resume_place": "label target_label via",
    "relocate": "label surface_uv rim_dir_xy grasp_mode handling",
    "carry": "label target_label handling relation via grasp_uv pick_yaw_rad rim_dir_xy grasp_mode wrist_servo approach_dir",
    "insert": "label target_label handling via grasp_uv pick_yaw_rad rim_dir_xy grasp_mode wrist_servo approach_dir spiral_search",
    "push": "label target_xyz approach_dir",
    "press": "label axis depth_m",
    "twist": "label angle_rad",
    "pull_articulated": "handle_label pull_axis_hint distance_m",
    "unscrew": "label",
    "inspect": "label",
    "preview": "label target_label via",
    "pinch_pull": "label target_xyz force_limit_n",
}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def scalar(x, lo, hi):
    return type(x) in (float, int) and lo <= x <= hi


def vec(v, n):
    return isinstance(v, list) and len(v) == n and all(scalar(x, -1e4, 1e4) for x in v)


def label(x):
    return isinstance(x, str) and 0 < len(x.strip()) <= 96


def validate(reply, size):
    """Validate the entire reply before any tag or motion side effect."""
    require(isinstance(reply, dict), "ExpectedObject")
    for flag in ("more", "done", "preempt"):
        require(type(reply.get(flag, False)) is bool, "InvalidFlag")
    require(isinstance(reply.get("goal", []), list), "InvalidGoal")
    tags, ops = reply.get("tags", []), reply.get("plan", [])
    require(
        isinstance(tags, list)
        and len(tags) <= 16
        and isinstance(ops, list)
        and len(ops) <= 8,
        "ProgramSize",
    )
    require(
        all(
            isinstance(g, dict)
            and all(label(g.get(k)) for k in ("subject", "relation", "target"))
            for g in reply.get("goal", [])
        ),
        "InvalidGoal",
    )
    require(not (ops and reply.get("done")), "ConflictingDone")
    seen = set()
    for tag in tags:
        require(isinstance(tag, dict) and label(tag.get("label")), "InvalidTag")
        require(tag["label"] not in seen, "DuplicateLabel")
        seen.add(tag["label"])
        box = tag.get("box_uv")
        if box is not None:
            require(
                vec(box, 4)
                and 0 <= box[0] < box[2] <= size
                and 0 <= box[1] < box[3] <= size,
                "InvalidBox",
            )
        else:
            require(type(tag.get("cluster_id")) is int, "MissingCluster")
    for i, op in enumerate(ops):
        require(
            isinstance(op, dict) and isinstance(op.get("skill"), str) and "args" in op,
            "InvalidOperation",
        )
        name, a = op["skill"], op["args"]
        require(
            name in FIELDS
            and isinstance(a, dict)
            and set(a) <= set(FIELDS[name].split()),
            "UnsupportedOperation",
        )
        require(
            label(a.get("handle_label" if name == "pull_articulated" else "label")),
            "MissingLabel",
        )
        if name in ("inspect", "preview", "resume_place"):
            require(
                len(ops) == 1 and not reply.get("more"), "ObservationMustStandAlone"
            )
        if name in ("carry", "insert", "preview", "resume_place"):
            require(
                label(a.get("target_label")) and a["label"] != a["target_label"],
                "MissingDestination",
            )
            via = a.get("via", [])
            require(isinstance(via, list) and len(via) <= 3, "InvalidVia")
            last = 0
            for p in via:
                require(
                    vec(p, 3)
                    and last < p[0]
                    and 0.1 <= p[0] <= 0.9
                    and abs(p[1]) <= 0.14
                    and 0 <= p[2] <= 0.08,
                    "InvalidVia",
                )
                last = p[0]
            require(not (via and "approach_dir" in a), "ConflictingApproaches")
        if "grasp_uv" in a:
            require(
                i == 0
                and vec(a["grasp_uv"], 2)
                and all(0 <= x < size for x in a["grasp_uv"]),
                "InvalidPixel",
            )
        if "handling" in a:
            require(a["handling"] in ("normal", "fragile"), "InvalidHandling")
        if name == "relocate":
            require(
                len(ops) == 1
                and vec(a.get("surface_uv"), 2)
                and all(0 <= x < size for x in a["surface_uv"]),
                "InvalidSurface",
            )
        if name in ("push", "pinch_pull"):
            require(vec(a.get("target_xyz"), 3), "MissingPosition")
        if name == "pinch_pull":
            require(scalar(a.get("force_limit_n"), 2, 20), "ForceLimitRequired")
        for k in ("approach_dir", "axis", "pull_axis_hint", "rim_dir_xy"):
            if k in a:
                require(
                    vec(a[k], 2 if k == "rim_dir_xy" else 3)
                    and 0.95 <= math.hypot(*a[k]) <= 1.05,
                    "InvalidAxis",
                )
        for k, limits in {
            "angle_rad": (-3.15, 3.15),
            "distance_m": (0.005, 0.25),
            "depth_m": (0.001, 0.05),
            "pick_yaw_rad": (-3.15, 3.15),
        }.items():
            if k in a and not (k == "pick_yaw_rad" and a[k] == "auto"):
                require(scalar(a[k], *limits), "InvalidRange")
        for k in ("wrist_servo", "spiral_search"):
            if k in a:
                require(type(a[k]) is bool, "InvalidFlag")
        if "relation" in a:
            require(
                a["relation"] in ("left_of", "right_of", "in_front_of", "behind"),
                "InvalidRelation",
            )
        if "grasp_mode" in a:
            require(
                a["grasp_mode"]
                in ("rim", "handle", "center", "ridge", "spine", "plate_scoop"),
                "InvalidGrasp",
            )
    return reply


def confirm_bindings(reply, world, size):
    """Require agreement when the planner supplies independent image bounds."""
    for tag in reply.get("tags", []):
        if "confirm_box" not in tag:
            continue
        box = tag["confirm_box"]
        require(vec(box, 4) and "box_uv" not in tag and type(tag.get("cluster_id")) is int
                and 0 <= box[0] < box[2] <= size and 0 <= box[1] < box[3] <= size,
                "InvalidConfirmation")
        matches = [c.get("pixel_uv") for c in world.get("clusters", [])
                   if c.get("cluster_id") == tag["cluster_id"]]
        require(len(matches) == 1 and vec(matches[0], 2)
                and all(box[i] <= matches[0][i] < box[i+2] for i in range(2)),
                "BindingConflict " + tag["label"])
    return reply
