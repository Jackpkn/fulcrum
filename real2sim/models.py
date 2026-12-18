"""Strongly-typed SceneSpec and retrieval data contracts matching `crates/fulcrum-real2sim`."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Interval:
    min: float
    max: float

    def validate(self, field_name: str, *, positive_only: bool = False) -> None:
        if not (math.isfinite(self.min) and math.isfinite(self.max)):
            raise ValueError(f"{field_name} bounds must be finite")
        if self.min > self.max:
            raise ValueError(f"{field_name} min ({self.min}) > max ({self.max})")
        if positive_only and self.min <= 0.0:
            raise ValueError(f"{field_name} min ({self.min}) must be > 0")

    def to_dict(self) -> dict[str, float]:
        return {"min": float(self.min), "max": float(self.max)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Interval:
        return cls(min=float(data["min"]), max=float(data["max"]))


@dataclass(frozen=True)
class GeomShape:
    kind: str  # "box" | "hollow_box" | "cylinder" | "hollow_cylinder" | "bottle" | "sphere" | "capsule" | "mesh"
    half_extents: tuple[float, float, float] | None = None
    wall_thickness: float | None = None
    radius: float | None = None
    half_height: float | None = None
    segments: int = 12
    body_radius: float | None = None
    body_half_height: float | None = None
    neck_radius: float | None = None
    neck_half_height: float | None = None
    asset_path: str | None = None
    scale: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "box":
            if self.half_extents is None:
                raise ValueError("box GeomShape requires half_extents")
            return {"kind": "box", "half_extents": list(self.half_extents)}
        if self.kind == "hollow_box":
            if self.half_extents is None or self.wall_thickness is None:
                raise ValueError("hollow_box GeomShape requires half_extents and wall_thickness")
            return {
                "kind": "hollow_box",
                "half_extents": list(self.half_extents),
                "wall_thickness": float(self.wall_thickness),
            }
        if self.kind in ("cylinder", "capsule"):
            if self.radius is None or self.half_height is None:
                raise ValueError(f"{self.kind} GeomShape requires radius and half_height")
            return {"kind": self.kind, "radius": float(self.radius), "half_height": float(self.half_height)}
        if self.kind == "hollow_cylinder":
            if self.radius is None or self.half_height is None or self.wall_thickness is None:
                raise ValueError("hollow_cylinder GeomShape requires radius, half_height, wall_thickness")
            return {
                "kind": "hollow_cylinder",
                "radius": float(self.radius),
                "half_height": float(self.half_height),
                "wall_thickness": float(self.wall_thickness),
                "segments": int(self.segments),
            }
        if self.kind == "bottle":
            if (
                self.body_radius is None
                or self.body_half_height is None
                or self.neck_radius is None
                or self.neck_half_height is None
            ):
                raise ValueError("bottle GeomShape requires body_radius, body_half_height, neck_radius, neck_half_height")
            return {
                "kind": "bottle",
                "body_radius": float(self.body_radius),
                "body_half_height": float(self.body_half_height),
                "neck_radius": float(self.neck_radius),
                "neck_half_height": float(self.neck_half_height),
            }
        if self.kind == "sphere":
            if self.radius is None:
                raise ValueError("sphere GeomShape requires radius")
            return {"kind": "sphere", "radius": float(self.radius)}
        if self.kind == "mesh":
            if not self.asset_path or self.scale is None:
                raise ValueError("mesh GeomShape requires asset_path and scale")
            return {"kind": "mesh", "asset_path": self.asset_path, "scale": list(self.scale)}
        raise ValueError(f"Unsupported GeomShape kind: {self.kind!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeomShape:
        kind = str(data["kind"])
        if kind == "box":
            hx = tuple(float(v) for v in data["half_extents"])
            if len(hx) != 3:
                raise ValueError("box half_extents must have 3 elements")
            return cls(kind="box", half_extents=hx)  # type: ignore[arg-type]
        if kind == "hollow_box":
            hx = tuple(float(v) for v in data["half_extents"])
            if len(hx) != 3:
                raise ValueError("hollow_box half_extents must have 3 elements")
            return cls(kind="hollow_box", half_extents=hx, wall_thickness=float(data["wall_thickness"]))  # type: ignore[arg-type]
        if kind in ("cylinder", "capsule"):
            return cls(kind=kind, radius=float(data["radius"]), half_height=float(data["half_height"]))
        if kind == "hollow_cylinder":
            return cls(
                kind="hollow_cylinder",
                radius=float(data["radius"]),
                half_height=float(data["half_height"]),
                wall_thickness=float(data["wall_thickness"]),
                segments=int(data.get("segments", 12)),
            )
        if kind == "bottle":
            return cls(
                kind="bottle",
                body_radius=float(data["body_radius"]),
                body_half_height=float(data["body_half_height"]),
                neck_radius=float(data["neck_radius"]),
                neck_half_height=float(data["neck_half_height"]),
            )
        if kind == "sphere":
            return cls(kind="sphere", radius=float(data["radius"]))
        if kind == "mesh":
            sc = tuple(float(v) for v in data["scale"])
            if len(sc) != 3:
                raise ValueError("mesh scale must have 3 elements")
            return cls(kind="mesh", asset_path=str(data["asset_path"]), scale=sc)  # type: ignore[arg-type]
        raise ValueError(f"Unsupported GeomShape kind: {kind!r}")


@dataclass(frozen=True)
class OpticalMaterial:
    kind: str  # "opaque" | "glass" | "clear_plastic" | "ceramic" | "metal" | "wood"
    specular: float = 0.5
    shininess: float = 0.5
    max_safe_force_n: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": str(self.kind),
            "specular": float(self.specular),
            "shininess": float(self.shininess),
        }
        if self.max_safe_force_n is not None:
            out["max_safe_force_n"] = float(self.max_safe_force_n)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpticalMaterial:
        msf = data.get("max_safe_force_n")
        return cls(
            kind=str(data["kind"]),
            specular=float(data.get("specular", 0.5)),
            shininess=float(data.get("shininess", 0.5)),
            max_safe_force_n=float(msf) if msf is not None else None,
        )


@dataclass(frozen=True)
class PhysicsBand:
    mass_kg: Interval
    friction: Interval
    pose_jitter_xy_m: float = 0.0
    yaw_jitter_rad: float = 0.0

    def validate(self, owner: str) -> None:
        self.mass_kg.validate(f"{owner}.mass_kg", positive_only=True)
        self.friction.validate(f"{owner}.friction", positive_only=True)
        if not math.isfinite(self.pose_jitter_xy_m) or self.pose_jitter_xy_m < 0.0:
            raise ValueError(f"{owner}.pose_jitter_xy_m must be finite and >= 0")
        if not math.isfinite(self.yaw_jitter_rad) or self.yaw_jitter_rad < 0.0:
            raise ValueError(f"{owner}.yaw_jitter_rad must be finite and >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mass_kg": self.mass_kg.to_dict(),
            "friction": self.friction.to_dict(),
            "pose_jitter_xy_m": float(self.pose_jitter_xy_m),
            "yaw_jitter_rad": float(self.yaw_jitter_rad),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicsBand:
        return cls(
            mass_kg=Interval.from_dict(data["mass_kg"]),
            friction=Interval.from_dict(data["friction"]),
            pose_jitter_xy_m=float(data.get("pose_jitter_xy_m", 0.0)),
            yaw_jitter_rad=float(data.get("yaw_jitter_rad", 0.0)),
        )


@dataclass(frozen=True)
class ArticulationSpec:
    joint_name: str
    kind: str  # "hinge" | "slide"
    axis: tuple[float, float, float]
    anchor_local: tuple[float, float, float]
    range: Interval
    damping: Interval
    child_shape: GeomShape
    child_offset_local: tuple[float, float, float]
    child_mass_kg: float
    motorized: bool = False
    max_effort: float = 20.0
    child_rgba: tuple[float, float, float, float] = (0.62, 0.52, 0.40, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_name": self.joint_name,
            "kind": self.kind,
            "axis": list(self.axis),
            "anchor_local": list(self.anchor_local),
            "range": self.range.to_dict(),
            "damping": self.damping.to_dict(),
            "motorized": bool(self.motorized),
            "max_effort": float(self.max_effort),
            "child_shape": self.child_shape.to_dict(),
            "child_offset_local": list(self.child_offset_local),
            "child_mass_kg": float(self.child_mass_kg),
            "child_rgba": list(self.child_rgba),
        }


@dataclass(frozen=True)
class ObjectSpec:
    id: str
    category: str
    pos_xyz: tuple[float, float, float]
    shape: GeomShape
    physics: PhysicsBand
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    movable: bool = True
    rgba: tuple[float, float, float, float] = (0.75, 0.30, 0.25, 1.0)
    material: OpticalMaterial | None = None
    inside_of: str | None = None
    articulation: ArticulationSpec | None = None
    source_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "category": self.category,
            "pos_xyz": list(self.pos_xyz),
            "quat_wxyz": list(self.quat_wxyz),
            "shape": self.shape.to_dict(),
            "physics": self.physics.to_dict(),
            "movable": bool(self.movable),
            "rgba": list(self.rgba),
        }
        if self.material is not None:
            out["material"] = self.material.to_dict()
        if self.inside_of is not None:
            out["inside_of"] = self.inside_of
        if self.articulation is not None:
            out["articulation"] = self.articulation.to_dict()
        if self.source_note is not None:
            out["source_note"] = self.source_note
        return out


@dataclass(frozen=True)
class SupportSpec:
    name: str
    center_xyz: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    friction: Interval
    rgba: tuple[float, float, float, float] = (0.78, 0.72, 0.62, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center_xyz": list(self.center_xyz),
            "half_extents": list(self.half_extents),
            "friction": self.friction.to_dict(),
            "rgba": list(self.rgba),
        }


@dataclass(frozen=True)
class CameraSpec:
    name: str
    pos_xyz: tuple[float, float, float]
    xyaxes: tuple[float, float, float, float, float, float]
    fovy_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pos_xyz": list(self.pos_xyz),
            "xyaxes": list(self.xyaxes),
            "fovy_deg": float(self.fovy_deg),
        }


@dataclass(frozen=True)
class GripperProbeSpec:
    start_xyz: tuple[float, float, float]
    workspace_min: tuple[float, float, float]
    workspace_max: tuple[float, float, float]
    max_force_n: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_xyz": list(self.start_xyz),
            "workspace_min": list(self.workspace_min),
            "workspace_max": list(self.workspace_max),
            "max_force_n": float(self.max_force_n),
        }


@dataclass(frozen=True)
class SceneSpec:
    scene_name: str
    support: SupportSpec
    objects: list[ObjectSpec]
    timestep_s: float = 0.002
    gravity_z: float = -9.81
    cameras: list[CameraSpec] = field(default_factory=list)
    gripper_probe: GripperProbeSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "scene_name": self.scene_name,
            "timestep_s": float(self.timestep_s),
            "gravity_z": float(self.gravity_z),
            "support": self.support.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
            "cameras": [c.to_dict() for c in self.cameras],
        }
        if self.gripper_probe is not None:
            out["gripper_probe"] = self.gripper_probe.to_dict()
        return out


@dataclass(frozen=True)
class DraftObject:
    """Initial semantic extraction of an object from visual frames before catalog grounding."""

    id: str
    query: str
    category: str
    pos_xyz: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    movable: bool
    suggested_shape: GeomShape | None = None
    suggested_physics: PhysicsBand | None = None
    suggested_material: OpticalMaterial | None = None
    inside_of: str | None = None
    bbox_norm_xyxy: tuple[float, float, float, float] | None = None
    suggested_articulation: ArticulationSpec | None = None


@lru_cache(maxsize=32)
def obj_mesh_bounds(asset_path: str) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Reads axis-aligned min/max bounds from a Wavefront .obj mesh if present locally."""
    p = Path(asset_path)
    if not p.is_file() or p.suffix.lower() != ".obj":
        return None
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    xs.append(float(parts[1]))
                    ys.append(float(parts[2]))
                    zs.append(float(parts[3]))
    if not xs:
        return None
    return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))


def shape_bottom_offset(shape: GeomShape) -> float:
    """Vertical distance from body origin down to lowest geometric point."""
    if shape.kind in ("box", "hollow_box") and shape.half_extents is not None:
        return float(shape.half_extents[2])
    if shape.kind in ("cylinder", "hollow_cylinder") and shape.half_height is not None:
        return float(shape.half_height)
    if shape.kind == "bottle" and shape.body_half_height is not None and shape.neck_half_height is not None:
        return float(shape.body_half_height + shape.neck_half_height)
    if shape.kind == "sphere" and shape.radius is not None:
        return float(shape.radius)
    if shape.kind == "capsule" and shape.radius is not None and shape.half_height is not None:
        return float(shape.radius + shape.half_height)
    if shape.kind == "mesh" and shape.asset_path and shape.scale:
        bounds = obj_mesh_bounds(shape.asset_path)
        if bounds is not None:
            return float(-bounds[0][2] * shape.scale[2])
    return 0.045


def shape_xy_radius(shape: GeomShape) -> float:
    """Approximate horizontal bounding radius in meters."""
    if shape.kind in ("box", "hollow_box") and shape.half_extents is not None:
        return math.hypot(shape.half_extents[0], shape.half_extents[1])
    if shape.kind in ("cylinder", "hollow_cylinder", "sphere", "capsule") and shape.radius is not None:
        return float(shape.radius)
    if shape.kind == "bottle" and shape.body_radius is not None:
        return float(shape.body_radius)
    if shape.kind == "mesh" and shape.asset_path and shape.scale:
        bounds = obj_mesh_bounds(shape.asset_path)
        if bounds is not None:
            dx = (bounds[1][0] - bounds[0][0]) * shape.scale[0]
            dy = (bounds[1][1] - bounds[0][1]) * shape.scale[1]
            return 0.5 * max(dx, dy)
    return 0.055


@dataclass(frozen=True)
class DraftScene:
    scene_name: str
    support: SupportSpec
    objects: list[DraftObject]
    table_quad_norm: tuple[tuple[float, float], ...] | None = None
    cameras: list[CameraSpec] = field(default_factory=list)
    gripper_probe: GripperProbeSpec | None = None


@dataclass(frozen=True)
class RetrievedAsset:
    """Physical + geometric asset metadata retrieved from local catalogs or external lookup."""

    canonical_name: str
    shape: GeomShape
    physics: PhysicsBand
    movable: bool
    material: OpticalMaterial | None = None
    rgba: tuple[float, float, float, float] | None = None
    articulation: ArticulationSpec | None = None
    reference_urls: tuple[str, ...] = ()
    source: str = "catalog"
