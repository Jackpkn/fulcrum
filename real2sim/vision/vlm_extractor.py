"""Extracts structured `DraftScene` layouts from room/table images via an injected `VLMProvider`."""

from __future__ import annotations

from typing import Any, Sequence

from real2sim.vision.providers import VLMProvider
from real2sim.interfaces import SceneExtractor
from real2sim.models import (
    ArticulationSpec,
    DraftObject,
    DraftScene,
    GeomShape,
    GripperProbeSpec,
    Interval,
    OpticalMaterial,
    PhysicsBand,
    SupportSpec,
)

_SYSTEM_PROMPT = """You are a Real-to-Simulation physics scene parser.
Inspect the provided image(s) and return ONE valid JSON object only (no extra prose) matching:
{
  "scene_name": "<ascii_identifier>",
  "table_quad_xy": [[x_fl, y_fl], [x_fr, y_fr], [x_br, y_br], [x_bl, y_bl]],
  "support": {
    "name": "table",
    "center_xyz": [0.5, 0.0, 0.35],
    "half_extents": [0.45, 0.55, 0.05],
    "friction": {"min": 0.35, "max": 0.80},
    "rgba": [0.78, 0.72, 0.62, 1.0]
  },
  "objects": [
    {
      "id": "<unique_ascii_id>",
      "query": "<specific product/object name for catalog or web lookup>",
      "category": "<object category>",
      "bbox_xyxy": [xmin, ymin, xmax, ymax],
      "pos_xyz": [x, y, z],
      "rgba": [r, g, b, a],
      "movable": true,
      "inside_of": null,
      "material": {"kind": "opaque", "specular": 0.5, "shininess": 0.5, "max_safe_force_n": null},
      "shape": {"kind": "box", "half_extents": [hx, hy, hz]},
      "physics": {"mass_kg": {"min": m_lo, "max": m_hi}, "friction": {"min": f_lo, "max": f_hi}},
      "articulation": null
    }
  ]
}
2D Image Annotation Rules (0..1000 normalized pixels, [0,0]=top-left, [1000,1000]=bottom-right):
- "table_quad_xy": 4 visible tabletop corners in order [front-left, front-right, back-right, back-left] (where the support surface meets its front edge and back edge).
- "bbox_xyxy": tight 2D bounding box [xmin, ymin, xmax, ymax] around each foreground object for SAM pixel segmentation.
Camera & World Coordinate Convention (right-handed, meters):
- The camera views the workbench from -X looking toward +X.
- Therefore LEFT in the image = POSITIVE Y (+y), RIGHT in the image = NEGATIVE Y (-y).
- CLOSER to camera = smaller X; FURTHER back = larger X. UP = +Z.
Allowed shape schemas:
- {"kind": "box", "half_extents": [hx, hy, hz]} (solid rectangular objects only)
- {"kind": "hollow_box", "half_extents": [hx, hy, hz], "wall_thickness": t} (use for open baskets, trays, bins, crates)
- {"kind": "cylinder", "radius": r, "half_height": hh} (cans, solid cylinders)
- {"kind": "hollow_cylinder", "radius": r, "half_height": hh, "wall_thickness": t, "segments": 14} (use for glass jars, bowls, cups, tumblers; ensure radius > inner items + t)
- {"kind": "bottle", "body_radius": rb, "body_half_height": hhb, "neck_radius": rn, "neck_half_height": hhn} (use for water/soda/Pepsi/glass bottles; center z = table_top + hhb + hhn)
- {"kind": "sphere", "radius": r}
- {"kind": "capsule", "radius": r, "half_height": hh}
Allowed material.kind: "opaque" | "glass" | "clear_plastic" | "ceramic" | "metal" | "wood".
For glass or transparent plastic objects, set material.kind to "glass" or "clear_plastic", rgba alpha in [0.28, 0.45], low friction (0.15..0.38), and max_safe_force_n (e.g. 15.0 for glass).
Set "inside_of" to the container object's "id" whenever an item sits inside a basket, jar, bowl, or tray.
Keep at least 0.02 m horizontal gap between neighboring free tabletop objects so they do not overlap.
Return only the JSON object. All units in meters and kilograms."""


class VlmSceneExtractor(SceneExtractor):
    """Uses any `VLMProvider` (OpenAI, Gemini, Claude) to produce a validated `DraftScene`."""

    def __init__(self, provider: VLMProvider) -> None:
        self._provider = provider

    def extract(self, images_b64: Sequence[tuple[str, str]], hint: str = "") -> DraftScene:
        if not images_b64:
            raise ValueError("VlmSceneExtractor.extract requires at least one image")
        goal = hint.strip() or "Reconstruct support surface, objects, materials, and joints from views."
        raw = self._provider.decide_tool_call(
            system_prompt=_SYSTEM_PROMPT,
            world_state={"num_views": len(images_b64)},
            user_goal=goal,
            images_b64=list(images_b64),
        )
        return parse_draft_scene(raw)


def parse_draft_scene(raw: dict[str, Any]) -> DraftScene:
    if "scene_name" not in raw or "support" not in raw or "objects" not in raw:
        raise ValueError("VLM response missing required keys: scene_name, support, objects")

    sup_raw = raw["support"]
    support = SupportSpec(
        name=str(sup_raw["name"]),
        center_xyz=_vec3(sup_raw["center_xyz"], "support.center_xyz"),
        half_extents=_vec3(sup_raw["half_extents"], "support.half_extents"),
        friction=Interval.from_dict(sup_raw["friction"]),
        rgba=_vec4(sup_raw.get("rgba", [0.78, 0.72, 0.62, 1.0]), "support.rgba"),
    )

    objects: list[DraftObject] = []
    for item in raw["objects"]:
        shape = GeomShape.from_dict(item["shape"]) if item.get("shape") else None
        physics = PhysicsBand.from_dict(item["physics"]) if item.get("physics") else None
        mat = OpticalMaterial.from_dict(item["material"]) if item.get("material") else None
        art = _parse_articulation(item["articulation"]) if item.get("articulation") else None
        bbox = _norm_bbox_xyxy(item.get("bbox_xyxy"))
        objects.append(
            DraftObject(
                id=str(item["id"]),
                query=str(item["query"]),
                category=str(item["category"]),
                pos_xyz=_vec3(item["pos_xyz"], f"{item['id']}.pos_xyz"),
                rgba=_vec4(item.get("rgba", [0.75, 0.30, 0.25, 1.0]), f"{item['id']}.rgba"),
                movable=bool(item.get("movable", True)),
                suggested_shape=shape,
                suggested_physics=physics,
                suggested_material=mat,
                inside_of=str(item["inside_of"]) if item.get("inside_of") else None,
                bbox_norm_xyxy=bbox,
                suggested_articulation=art,
            )
        )

    table_quad = _norm_quad(raw.get("table_quad_xy"))

    probe = None
    if raw.get("gripper_probe"):
        pr = raw["gripper_probe"]
        probe = GripperProbeSpec(
            start_xyz=_vec3(pr["start_xyz"], "probe.start_xyz"),
            workspace_min=_vec3(pr["workspace_min"], "probe.workspace_min"),
            workspace_max=_vec3(pr["workspace_max"], "probe.workspace_max"),
            max_force_n=float(pr["max_force_n"]),
        )

    return DraftScene(
        scene_name=str(raw["scene_name"]),
        support=support,
        objects=objects,
        table_quad_norm=table_quad,
        gripper_probe=probe,
    )


def _parse_articulation(raw: dict[str, Any]) -> ArticulationSpec:
    return ArticulationSpec(
        joint_name=str(raw["joint_name"]),
        kind=str(raw["kind"]),
        axis=_vec3(raw["axis"], "articulation.axis"),
        anchor_local=_vec3(raw["anchor_local"], "articulation.anchor_local"),
        range=Interval.from_dict(raw["range"]),
        damping=Interval.from_dict(raw["damping"]),
        child_shape=GeomShape.from_dict(raw["child_shape"]),
        child_offset_local=_vec3(raw["child_offset_local"], "articulation.child_offset_local"),
        child_mass_kg=float(raw["child_mass_kg"]),
        motorized=bool(raw.get("motorized", False)),
        max_effort=float(raw.get("max_effort", 20.0)),
        child_rgba=_vec4(raw.get("child_rgba", [0.62, 0.52, 0.40, 1.0]), "articulation.child_rgba"),
    )


def _vec3(vals: Any, name: str) -> tuple[float, float, float]:
    seq = list(vals)
    if len(seq) != 3:
        raise ValueError(f"{name} must have length 3")
    return (float(seq[0]), float(seq[1]), float(seq[2]))


def _vec4(vals: Any, name: str) -> tuple[float, float, float, float]:
    seq = list(vals)
    if len(seq) != 4:
        raise ValueError(f"{name} must have length 4")
    return (float(seq[0]), float(seq[1]), float(seq[2]), float(seq[3]))


def _norm_coord_pair(x: float, y: float) -> tuple[float, float]:
    scale = 1000.0 if (x > 1.0 or y > 1.0) else 1.0
    return (
        max(0.0, min(1.0, float(x) / scale)),
        max(0.0, min(1.0, float(y) / scale)),
    )


def _norm_bbox_xyxy(vals: Any) -> tuple[float, float, float, float] | None:
    if not vals:
        return None
    seq = [float(v) for v in vals]
    if len(seq) != 4:
        return None
    scale = 1000.0 if max(seq) > 1.0 else 1.0
    x1, y1, x2, y2 = (max(0.0, min(1.0, v / scale)) for v in seq)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _norm_quad(vals: Any) -> tuple[tuple[float, float], ...] | None:
    if not vals:
        return None
    pts = list(vals)
    if len(pts) != 4:
        return None
    return tuple(_norm_coord_pair(float(p[0]), float(p[1])) for p in pts)
