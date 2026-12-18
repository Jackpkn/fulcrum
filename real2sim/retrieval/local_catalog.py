"""Local physical-prior & YCB asset retriever (SOLID Strategy matching catalog entries)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from real2sim.interfaces import AssetRetriever
from real2sim.models import (
    ArticulationSpec,
    DraftObject,
    GeomShape,
    Interval,
    OpticalMaterial,
    PhysicsBand,
    RetrievedAsset,
)


@dataclass(frozen=True)
class _CatalogEntry:
    canonical_name: str
    keywords: tuple[str, ...]
    shape: GeomShape
    physics: PhysicsBand
    movable: bool
    material: OpticalMaterial | None = None
    rgba: tuple[float, float, float, float] | None = None
    ycb_dir_hint: str | None = None
    articulation: ArticulationSpec | None = None


_BUILTIN_CATALOG: tuple[_CatalogEntry, ...] = (
    # Open hollow containers first so baskets/trays/jars never collapse into solid blocks.
    _CatalogEntry(
        canonical_name="wire_basket",
        keywords=("wire basket", "mesh basket", "basket"),
        shape=GeomShape(kind="hollow_box", half_extents=(0.11, 0.13, 0.045), wall_thickness=0.008),
        physics=PhysicsBand(mass_kg=Interval(0.25, 0.85), friction=Interval(0.35, 0.78), pose_jitter_xy_m=0.01, yaw_jitter_rad=0.2),
        movable=True,
        material=OpticalMaterial(kind="metal", specular=0.80, shininess=0.75),
    ),
    _CatalogEntry(
        canonical_name="storage_crate",
        keywords=("storage tray", "tray", "bin", "crate"),
        shape=GeomShape(kind="hollow_box", half_extents=(0.11, 0.13, 0.045), wall_thickness=0.008),
        physics=PhysicsBand(mass_kg=Interval(0.25, 0.85), friction=Interval(0.38, 0.78), pose_jitter_xy_m=0.01, yaw_jitter_rad=0.2),
        movable=True,
        material=OpticalMaterial(kind="opaque", specular=0.45, shininess=0.45),
    ),
    _CatalogEntry(
        canonical_name="glass_jar",
        keywords=(
            "glass jar",
            "mason jar",
            "storage jar",
            "cookie jar",
            "jar",
            "drinking glass",
            "glass cup",
            "tumbler",
            "wine glass",
            "beaker",
        ),
        shape=GeomShape(kind="hollow_cylinder", radius=0.058, half_height=0.085, wall_thickness=0.006, segments=14),
        physics=PhysicsBand(mass_kg=Interval(0.24, 0.65), friction=Interval(0.15, 0.35), pose_jitter_xy_m=0.015, yaw_jitter_rad=0.3),
        movable=True,
        material=OpticalMaterial(kind="glass", specular=0.98, shininess=0.95, max_safe_force_n=15.0),
        rgba=(0.78, 0.93, 0.98, 0.34),
    ),
    _CatalogEntry(
        canonical_name="clear_plastic_cup",
        keywords=("plastic cup", "clear cup", "disposable cup"),
        shape=GeomShape(kind="hollow_cylinder", radius=0.040, half_height=0.052, wall_thickness=0.004, segments=12),
        physics=PhysicsBand(mass_kg=Interval(0.015, 0.12), friction=Interval(0.20, 0.48), pose_jitter_xy_m=0.015, yaw_jitter_rad=0.3),
        movable=True,
        material=OpticalMaterial(kind="clear_plastic", specular=0.88, shininess=0.85, max_safe_force_n=12.0),
        rgba=(0.84, 0.92, 0.98, 0.48),
    ),
    _CatalogEntry(
        canonical_name="mustard_bottle",
        keywords=("mustard", "mustard bottle"),
        shape=GeomShape(kind="bottle", body_radius=0.036, body_half_height=0.068, neck_radius=0.015, neck_half_height=0.026),
        physics=PhysicsBand(mass_kg=Interval(0.25, 0.60), friction=Interval(0.32, 0.78), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        material=OpticalMaterial(kind="opaque", specular=0.45, shininess=0.45),
        ycb_dir_hint="006_mustard_bottle",
    ),
    _CatalogEntry(
        canonical_name="glass_bottle",
        keywords=("glass bottle", "wine bottle", "beer bottle"),
        shape=GeomShape(kind="bottle", body_radius=0.036, body_half_height=0.075, neck_radius=0.014, neck_half_height=0.035),
        physics=PhysicsBand(mass_kg=Interval(0.30, 0.78), friction=Interval(0.15, 0.35), pose_jitter_xy_m=0.015, yaw_jitter_rad=0.3),
        movable=True,
        material=OpticalMaterial(kind="glass", specular=0.95, shininess=0.92, max_safe_force_n=18.0),
        rgba=(0.76, 0.92, 0.85, 0.45),
    ),
    _CatalogEntry(
        canonical_name="plastic_bottle",
        keywords=("bottle", "pepsi bottle", "coke bottle", "water bottle", "soda bottle", "plastic bottle"),
        shape=GeomShape(kind="bottle", body_radius=0.034, body_half_height=0.068, neck_radius=0.014, neck_half_height=0.028),
        physics=PhysicsBand(mass_kg=Interval(0.035, 0.55), friction=Interval(0.22, 0.55), pose_jitter_xy_m=0.015, yaw_jitter_rad=0.3),
        movable=True,
        material=OpticalMaterial(kind="clear_plastic", specular=0.92, shininess=0.90, max_safe_force_n=25.0),
        rgba=(0.76, 0.90, 0.98, 0.40),
    ),
    _CatalogEntry(
        canonical_name="aluminum_beverage_can",
        keywords=("soda can", "coke", "pepsi", "sprite", "aluminum can", "beverage can", "355ml", "beer can"),
        shape=GeomShape(kind="cylinder", radius=0.033, half_height=0.061),
        physics=PhysicsBand(mass_kg=Interval(0.015, 0.38), friction=Interval(0.22, 0.78), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        material=OpticalMaterial(kind="metal", specular=0.82, shininess=0.78),
    ),
    _CatalogEntry(
        canonical_name="ceramic_mug",
        keywords=("mug", "coffee mug", "cup", "coffee cup", "tea cup"),
        shape=GeomShape(kind="hollow_cylinder", radius=0.042, half_height=0.048, wall_thickness=0.006, segments=12),
        physics=PhysicsBand(mass_kg=Interval(0.24, 0.55), friction=Interval(0.35, 0.85), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.6),
        movable=True,
        material=OpticalMaterial(kind="ceramic", specular=0.65, shininess=0.65, max_safe_force_n=22.0),
        ycb_dir_hint="025_mug",
    ),
    _CatalogEntry(
        canonical_name="ceramic_bowl",
        keywords=("bowl", "cereal bowl", "soup bowl", "mixing bowl"),
        shape=GeomShape(kind="hollow_cylinder", radius=0.078, half_height=0.032, wall_thickness=0.007, segments=12),
        physics=PhysicsBand(mass_kg=Interval(0.25, 0.75), friction=Interval(0.35, 0.82), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        material=OpticalMaterial(kind="ceramic", specular=0.65, shininess=0.65, max_safe_force_n=22.0),
        ycb_dir_hint="024_bowl",
    ),
    _CatalogEntry(
        canonical_name="ceramic_plate",
        keywords=("plate", "dinner plate", "dish", "saucer"),
        shape=GeomShape(kind="cylinder", radius=0.115, half_height=0.012),
        physics=PhysicsBand(mass_kg=Interval(0.35, 0.85), friction=Interval(0.35, 0.80), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.2),
        movable=True,
        material=OpticalMaterial(kind="ceramic", specular=0.65, shininess=0.65, max_safe_force_n=22.0),
        ycb_dir_hint="029_plate",
    ),
    _CatalogEntry(
        canonical_name="soup_can",
        keywords=("soup can", "tomato soup", "campbell", "tin can", "food can"),
        shape=GeomShape(kind="cylinder", radius=0.034, half_height=0.051),
        physics=PhysicsBand(mass_kg=Interval(0.28, 0.48), friction=Interval(0.30, 0.80), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        material=OpticalMaterial(kind="metal", specular=0.75, shininess=0.70),
        ycb_dir_hint="005_tomato_soup_can",
    ),
    _CatalogEntry(
        canonical_name="banana",
        keywords=("banana", "yellow banana"),
        shape=GeomShape(kind="capsule", radius=0.018, half_height=0.075),
        physics=PhysicsBand(mass_kg=Interval(0.09, 0.16), friction=Interval(0.35, 0.75), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.5),
        movable=True,
        ycb_dir_hint="011_banana",
    ),
    _CatalogEntry(
        canonical_name="orange",
        keywords=("orange", "citrus", "ball"),
        shape=GeomShape(kind="sphere", radius=0.038),
        physics=PhysicsBand(mass_kg=Interval(0.11, 0.22), friction=Interval(0.32, 0.70), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.2),
        movable=True,
        ycb_dir_hint="017_orange",
    ),
    _CatalogEntry(
        canonical_name="storage_drawer",
        keywords=("drawer", "cabinet drawer", "pull drawer", "desk drawer"),
        shape=GeomShape(kind="box", half_extents=(0.14, 0.16, 0.08)),
        physics=PhysicsBand(mass_kg=Interval(4.0, 8.0), friction=Interval(0.45, 0.85), pose_jitter_xy_m=0.0, yaw_jitter_rad=0.0),
        movable=False,
        material=OpticalMaterial(kind="wood", specular=0.25, shininess=0.25),
        articulation=ArticulationSpec(
            joint_name="drawer_slide",
            kind="slide",
            axis=(-1.0, 0.0, 0.0),
            anchor_local=(0.0, 0.0, 0.0),
            range=Interval(0.0, 0.24),
            damping=Interval(1.5, 4.5),
            child_shape=GeomShape(kind="box", half_extents=(0.11, 0.13, 0.05)),
            child_offset_local=(-0.02, 0.0, 0.0),
            child_mass_kg=1.1,
            motorized=False,
            max_effort=25.0,
        ),
    ),
    _CatalogEntry(
        canonical_name="microwave_oven",
        keywords=("microwave", "toaster oven", "hinged door"),
        shape=GeomShape(kind="box", half_extents=(0.16, 0.22, 0.14)),
        physics=PhysicsBand(mass_kg=Interval(8.0, 14.0), friction=Interval(0.50, 0.90), pose_jitter_xy_m=0.0, yaw_jitter_rad=0.0),
        movable=False,
        material=OpticalMaterial(kind="metal", specular=0.70, shininess=0.70),
        articulation=ArticulationSpec(
            joint_name="door_hinge",
            kind="hinge",
            axis=(0.0, 0.0, 1.0),
            anchor_local=(0.0, -0.20, 0.0),
            range=Interval(0.0, 1.57),
            damping=Interval(0.4, 1.8),
            child_shape=GeomShape(kind="box", half_extents=(0.012, 0.20, 0.12)),
            child_offset_local=(-0.16, 0.0, 0.0),
            child_mass_kg=1.2,
            motorized=False,
            max_effort=18.0,
        ),
    ),
)


class LocalCatalogRetriever(AssetRetriever):
    """Matches draft object queries against known real-world physical priors & local mesh directories."""

    def __init__(self, ycb_root: Path | None = None) -> None:
        self._ycb_root = ycb_root

    def retrieve(self, draft: DraftObject) -> RetrievedAsset | None:
        # Match most-specific description first (`query`, then `category`, then `id`)
        # so positional suffixes in IDs like `can_in_basket` never hijack the container entry.
        for field_text in (draft.query, draft.category, draft.id):
            normalized = re.sub(r"[_-]+", " ", field_text.lower()).strip()
            if not normalized:
                continue
            for entry in _BUILTIN_CATALOG:
                if any(re.search(rf"\b{re.escape(kw)}\b", normalized) for kw in entry.keywords):
                    shape = self._maybe_resolve_mesh(entry) or entry.shape
                    art = self._scope_articulation_name(draft.id, entry.articulation)
                    return RetrievedAsset(
                        canonical_name=entry.canonical_name,
                        shape=shape,
                        physics=entry.physics,
                        movable=draft.movable if draft.movable == entry.movable else entry.movable,
                        material=entry.material,
                        rgba=entry.rgba,
                        articulation=art,
                        source="local_catalog",
                    )
        return None

    def _maybe_resolve_mesh(self, entry: _CatalogEntry) -> GeomShape | None:
        if not self._ycb_root or not entry.ycb_dir_hint:
            return None
        mesh = self._ycb_root / entry.ycb_dir_hint / "google_16k" / "textured.obj"
        if mesh.is_file():
            return GeomShape(kind="mesh", asset_path=str(mesh.resolve()), scale=(1.0, 1.0, 1.0))
        return None

    @staticmethod
    def _scope_articulation_name(obj_id: str, art: ArticulationSpec | None) -> ArticulationSpec | None:
        if art is None:
            return None
        return ArticulationSpec(
            joint_name=f"{obj_id}_{art.joint_name}",
            kind=art.kind,
            axis=art.axis,
            anchor_local=art.anchor_local,
            range=art.range,
            damping=art.damping,
            child_shape=art.child_shape,
            child_offset_local=art.child_offset_local,
            child_mass_kg=art.child_mass_kg,
            motorized=art.motorized,
            max_effort=art.max_effort,
            child_rgba=art.child_rgba,
        )
