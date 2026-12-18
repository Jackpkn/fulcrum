"""Local physical-prior & YCB asset retriever (SOLID Strategy matching catalog entries)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from real2sim.interfaces import AssetRetriever
from real2sim.models import (
    ArticulationSpec,
    DraftObject,
    GeomShape,
    Interval,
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
    ycb_dir_hint: str | None = None
    articulation: ArticulationSpec | None = None


_BUILTIN_CATALOG: tuple[_CatalogEntry, ...] = (
    _CatalogEntry(
        canonical_name="aluminum_beverage_can",
        keywords=("soda can", "coke", "pepsi", "sprite", "aluminum can", "beverage can", "355ml"),
        shape=GeomShape(kind="cylinder", radius=0.033, half_height=0.061),
        physics=PhysicsBand(mass_kg=Interval(0.015, 0.38), friction=Interval(0.22, 0.78), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
    ),
    _CatalogEntry(
        canonical_name="ceramic_mug",
        keywords=("mug", "coffee mug", "cup", "coffee cup", "tea cup"),
        shape=GeomShape(kind="cylinder", radius=0.042, half_height=0.048),
        physics=PhysicsBand(mass_kg=Interval(0.24, 0.55), friction=Interval(0.35, 0.85), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.6),
        movable=True,
        ycb_dir_hint="025_mug",
    ),
    _CatalogEntry(
        canonical_name="ceramic_bowl",
        keywords=("bowl", "cereal bowl", "soup bowl", "mixing bowl"),
        shape=GeomShape(kind="cylinder", radius=0.078, half_height=0.032),
        physics=PhysicsBand(mass_kg=Interval(0.25, 0.75), friction=Interval(0.35, 0.82), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        ycb_dir_hint="024_bowl",
    ),
    _CatalogEntry(
        canonical_name="ceramic_plate",
        keywords=("plate", "dinner plate", "dish", "saucer"),
        shape=GeomShape(kind="cylinder", radius=0.115, half_height=0.012),
        physics=PhysicsBand(mass_kg=Interval(0.35, 0.85), friction=Interval(0.35, 0.80), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.2),
        movable=True,
        ycb_dir_hint="029_plate",
    ),
    _CatalogEntry(
        canonical_name="soup_can",
        keywords=("soup can", "tomato soup", "campbell", "tin can", "food can"),
        shape=GeomShape(kind="cylinder", radius=0.034, half_height=0.051),
        physics=PhysicsBand(mass_kg=Interval(0.28, 0.48), friction=Interval(0.30, 0.80), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        ycb_dir_hint="005_tomato_soup_can",
    ),
    _CatalogEntry(
        canonical_name="plastic_bottle",
        keywords=("bottle", "water bottle", "mustard bottle", "condiment bottle"),
        shape=GeomShape(kind="cylinder", radius=0.035, half_height=0.095),
        physics=PhysicsBand(mass_kg=Interval(0.04, 0.55), friction=Interval(0.28, 0.78), pose_jitter_xy_m=0.02, yaw_jitter_rad=0.4),
        movable=True,
        ycb_dir_hint="006_mustard_bottle",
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
        haystack = f"{draft.query} {draft.category} {draft.id}".lower()
        for entry in _BUILTIN_CATALOG:
            if any(kw in haystack for kw in entry.keywords):
                shape = self._maybe_resolve_mesh(entry) or entry.shape
                art = self._scope_articulation_name(draft.id, entry.articulation)
                return RetrievedAsset(
                    canonical_name=entry.canonical_name,
                    shape=shape,
                    physics=entry.physics,
                    movable=draft.movable if draft.movable == entry.movable else entry.movable,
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
