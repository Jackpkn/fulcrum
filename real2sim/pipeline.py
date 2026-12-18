"""SOLID orchestrator composing extraction, catalog/web asset retrieval, compilation, and RL env."""

from __future__ import annotations

import base64
from dataclasses import replace
import io
import math
from typing import Sequence

import numpy as np
from PIL import Image

from real2sim.interfaces import AssetRetriever, BoxDetector, PixelSegmenter, SceneCompiler, SceneExtractor
from real2sim.models import (
    DraftObject,
    DraftScene,
    GeomShape,
    ObjectSpec,
    SceneSpec,
    SupportSpec,
    shape_bottom_offset,
    shape_xy_radius,
)
from real2sim.native_bridge import NativeSceneCompiler
from real2sim.rl.gym_env import ReachGoalTask, Real2SimVecEnv
from real2sim.vision.detector import concise_detection_queries, match_detected_box
from real2sim.vision.geometry_grounder import (
    fit_table_camera_and_homography,
    ground_objects_with_masks,
    render_segmentation_overlay,
    sample_table_rgba,
)


class MissingAssetPriorError(ValueError):
    """Raised explicitly when an extracted object lacks both retrieval hits and geometry/physics priors."""


class Real2SimPipeline:
    """Dependency-injected pipeline transforming visual views into verified physics RL environments."""

    def __init__(
        self,
        extractor: SceneExtractor,
        retriever: AssetRetriever,
        compiler: SceneCompiler | None = None,
        segmenter: PixelSegmenter | None = None,
        detector: BoxDetector | None = None,
    ) -> None:
        self._extractor = extractor
        self._retriever = retriever
        self._compiler = compiler or NativeSceneCompiler()
        self._segmenter = segmenter
        self._detector = detector
        self.last_segmentation_overlay: np.ndarray | None = None
        self.last_masks: list[np.ndarray | None] = []
        self.last_detection_report: dict[str, object] = {}

    def build_scene_spec(self, images_b64: Sequence[tuple[str, str]], hint: str = "") -> SceneSpec:
        draft_scene = self._extractor.extract(images_b64=images_b64, hint=hint)
        primary_rgb = _decode_primary_rgb(images_b64[0][1]) if (images_b64 and self._segmenter is not None) else None
        return self.ground_draft_scene(draft_scene, primary_rgb=primary_rgb)

    def ground_draft_scene(self, draft: DraftScene, *, primary_rgb: np.ndarray | None = None) -> SceneSpec:
        self.last_segmentation_overlay = None
        self.last_masks = []
        self.last_detection_report = {}
        resolved = [self._resolve_object(item) for item in draft.objects]
        support = draft.support
        cameras = list(draft.cameras)

        if self._segmenter is not None and primary_rgb is not None:
            h, w = primary_rgb.shape[:2]
            refined_boxes_norm = [item.bbox_norm_xyxy for item in draft.objects]
            if self._detector is not None and draft.objects:
                queries = concise_detection_queries([(d.query, d.category) for d in draft.objects])
                detections = self._detector.detect_boxes(primary_rgb, queries)
                used: set[int] = set()
                matched_map: dict[str, str] = {}
                draft_by_id = {d.id: i for i, d in enumerate(draft.objects)}
                # Match container parents first so `inside_of` children can use refined parent boxes.
                order = sorted(range(len(draft.objects)), key=lambda i: 1 if draft.objects[i].inside_of else 0)
                for idx in order:
                    item = draft.objects[idx]
                    p_box = None
                    if item.inside_of and item.inside_of in draft_by_id:
                        p_box = refined_boxes_norm[draft_by_id[item.inside_of]]
                    matched = match_detected_box(
                        query=item.query,
                        category=item.category,
                        vlm_box_norm=item.bbox_norm_xyxy,
                        detections=detections,
                        used_indices=used,
                        parent_box_norm=p_box,
                    )
                    if matched is not None:
                        det_idx, box_norm = matched
                        used.add(det_idx)
                        refined_boxes_norm[idx] = box_norm
                        matched_map[item.id] = detections[det_idx].label
                self.last_detection_report = {
                    "queries": queries,
                    "raw_detections": [
                        {"label": d.label, "score": round(d.score, 3), "box": [round(v, 3) for v in d.box_norm_xyxy]}
                        for d in detections
                    ],
                    "matched_objects": matched_map,
                }

            boxed = [
                (
                    i,
                    (
                        box_n[0] * w,
                        box_n[1] * h,
                        box_n[2] * w,
                        box_n[3] * h,
                    ),
                )
                for i, box_n in enumerate(refined_boxes_norm)
                if box_n is not None
            ]
            aligned_masks: list[np.ndarray | None] = [None] * len(resolved)
            if boxed:
                segs = self._segmenter.segment_boxes(primary_rgb, [b for _, b in boxed])
                for (idx, _), m in zip(boxed, segs):
                    aligned_masks[idx] = m
            valid_masks = [m for m in aligned_masks if m is not None]
            view = fit_table_camera_and_homography((h, w), support, draft.table_quad_norm)
            support = replace(
                support,
                rgba=sample_table_rgba(primary_rgb, draft.table_quad_norm, valid_masks, support.rgba),
            )
            resolved = ground_objects_with_masks(
                primary_rgb, resolved, aligned_masks, support, view, boxes_norm=refined_boxes_norm
            )
            self.last_masks = aligned_masks
            self.last_segmentation_overlay = render_segmentation_overlay(
                primary_rgb, resolved, aligned_masks, draft.table_quad_norm
            )
            if view.camera is not None:
                cameras = [view.camera, *(c for c in cameras if c.name != view.camera.name)]

        grounded = _ground_and_depenetrate_objects(resolved, support)
        spec = SceneSpec(
            scene_name=draft.scene_name,
            support=support,
            objects=grounded,
            cameras=cameras,
            gripper_probe=draft.gripper_probe,
        )
        # Validate immediately through the Rust/MuJoCo compiler (zero silent failures).
        self._compiler.compile_xml(spec)
        return spec

    def build_vec_env(
        self,
        spec: SceneSpec,
        task: ReachGoalTask,
        *,
        num_envs: int = 8,
        substeps: int = 5,
    ) -> Real2SimVecEnv:
        return Real2SimVecEnv(spec=spec, task=task, num_envs=num_envs, substeps=substeps)

    def _resolve_object(self, draft: DraftObject) -> ObjectSpec:
        retrieved = self._retriever.retrieve(draft)
        if retrieved is not None:
            rgba = draft.rgba
            if retrieved.rgba is not None and rgba[3] >= 0.95:
                rgba = (rgba[0], rgba[1], rgba[2], retrieved.rgba[3])
            shape = _merge_measured_dimensions(draft.suggested_shape, retrieved.shape)
            return ObjectSpec(
                id=draft.id,
                category=retrieved.canonical_name,
                pos_xyz=draft.pos_xyz,
                shape=shape,
                physics=retrieved.physics,
                movable=retrieved.movable,
                rgba=rgba,
                material=retrieved.material or draft.suggested_material,
                inside_of=draft.inside_of,
                articulation=retrieved.articulation or draft.suggested_articulation,
                source_note=f"{retrieved.source}:{','.join(retrieved.reference_urls)}"
                if retrieved.reference_urls
                else retrieved.source,
            )

        if draft.suggested_shape is None or draft.suggested_physics is None:
            raise MissingAssetPriorError(
                f"Object `{draft.id}` ({draft.query!r}) had no retrieval match and lacked explicit shape/physics priors"
            )
        return ObjectSpec(
            id=draft.id,
            category=draft.category,
            pos_xyz=draft.pos_xyz,
            shape=draft.suggested_shape,
            physics=draft.suggested_physics,
            movable=draft.movable,
            rgba=draft.rgba,
            material=draft.suggested_material,
            inside_of=draft.inside_of,
            articulation=draft.suggested_articulation,
            source_note="vision_extracted",
        )


def _decode_primary_rgb(img_b64: str) -> np.ndarray:
    raw = base64.b64decode(img_b64)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _merge_measured_dimensions(suggested: GeomShape | None, catalog_shape: GeomShape) -> GeomShape:
    """Preserve VLM-estimated proportions when upgrading solid primitives into hollow/bottle forms."""
    if suggested is None:
        return catalog_shape
    if catalog_shape.kind == "hollow_box" and suggested.kind in ("box", "hollow_box") and suggested.half_extents:
        t = suggested.wall_thickness or catalog_shape.wall_thickness or 0.008
        hx, hy, hz = suggested.half_extents
        t_safe = min(t, 0.45 * min(hx, hy, hz))
        return replace(catalog_shape, half_extents=(hx, hy, hz), wall_thickness=t_safe)
    if catalog_shape.kind == "hollow_cylinder" and suggested.kind in ("cylinder", "hollow_cylinder"):
        if suggested.radius and suggested.half_height:
            t = suggested.wall_thickness or catalog_shape.wall_thickness or 0.006
            t_safe = min(t, 0.45 * min(suggested.radius, suggested.half_height))
            return replace(catalog_shape, radius=suggested.radius, half_height=suggested.half_height, wall_thickness=t_safe)
    if catalog_shape.kind == "bottle" and suggested.kind == "bottle":
        return suggested
    if catalog_shape.kind == "bottle" and suggested.kind == "cylinder" and suggested.radius and suggested.half_height:
        body_hh = 0.71 * suggested.half_height
        neck_hh = max(0.015, 0.29 * suggested.half_height)
        neck_r = max(0.010, min(suggested.radius * 0.45, 0.020))
        return replace(
            catalog_shape,
            body_radius=suggested.radius,
            body_half_height=body_hh,
            neck_radius=neck_r,
            neck_half_height=neck_hh,
        )
    return catalog_shape


def _ground_and_depenetrate_objects(objects: list[ObjectSpec], support: SupportSpec) -> list[ObjectSpec]:
    """Resolves container cavity clearances (`inside_of`), tabletop grounding, and sibling XY overlap."""
    by_id: dict[str, ObjectSpec] = {o.id: o for o in objects}
    support_top = support.center_xyz[2] + support.half_extents[2]

    # Step 0: Auto-detect items already spawned geometrically inside a hollow container's cavity.
    containers = [o for o in objects if o.shape.kind in ("hollow_box", "hollow_cylinder")]
    for obj in objects:
        if obj.inside_of is not None or not obj.movable or obj.shape.kind in ("hollow_box", "hollow_cylinder"):
            continue
        cr = shape_xy_radius(obj.shape)
        for cont in containers:
            if cont.id != obj.id and _is_strictly_inside_xy(obj.pos_xyz, cr, cont):
                c_bot = cont.pos_xyz[2] - shape_bottom_offset(cont.shape)
                c_top = cont.pos_xyz[2] + shape_bottom_offset(cont.shape)
                if c_bot - 0.03 <= obj.pos_xyz[2] <= c_top + 0.06:
                    by_id[obj.id] = replace(by_id[obj.id], inside_of=cont.id)
                    break

    # Step 1: Ensure every parent container (`inside_of`) has enough hollow inner space for children.
    for child in list(by_id.values()):
        if not child.inside_of or child.inside_of not in by_id:
            continue
        parent = by_id[child.inside_of]
        child_r = shape_xy_radius(child.shape)
        if parent.shape.kind == "hollow_cylinder" and parent.shape.radius is not None:
            t = parent.shape.wall_thickness or 0.006
            min_outer_r = child_r + t + 0.014
            if parent.shape.radius < min_outer_r:
                by_id[parent.id] = replace(parent, shape=replace(parent.shape, radius=min_outer_r))
        elif parent.shape.kind == "hollow_box" and parent.shape.half_extents is not None:
            t = parent.shape.wall_thickness or 0.008
            hx, hy, hz = parent.shape.half_extents
            need_hx = max(hx, child_r + t + 0.014)
            need_hy = max(hy, child_r + t + 0.014)
            if need_hx > hx or need_hy > hy:
                by_id[parent.id] = replace(parent, shape=replace(parent.shape, half_extents=(need_hx, need_hy, hz)))

    # Step 2: Seat free tabletop objects cleanly onto support top (leaving meshes untouched if already above table).
    for oid, obj in list(by_id.items()):
        if obj.inside_of is not None:
            continue
        if obj.shape.kind == "mesh":
            z_safe = max(obj.pos_xyz[2], support_top + 0.042)
            by_id[oid] = replace(obj, pos_xyz=(obj.pos_xyz[0], obj.pos_xyz[1], z_safe))
            continue
        expected_z = support_top + shape_bottom_offset(obj.shape) + 0.0008
        if abs(obj.pos_xyz[2] - expected_z) < 0.065 or obj.pos_xyz[2] < expected_z:
            by_id[oid] = replace(obj, pos_xyz=(obj.pos_xyz[0], obj.pos_xyz[1], expected_z))

    # Step 3: Depenetrate sibling free tabletop objects in XY so adjacent items do not clip on frame 0.
    free_ids = [o.id for o in objects if by_id[o.id].inside_of is None]
    for _ in range(4):
        for i, id_a in enumerate(free_ids):
            for id_b in free_ids[i + 1 :]:
                oa, ob = by_id[id_a], by_id[id_b]
                if not oa.movable and not ob.movable:
                    continue
                ra = _effective_xy_footprint(oa.shape)
                rb = _effective_xy_footprint(ob.shape)
                dx = ob.pos_xyz[0] - oa.pos_xyz[0]
                dy = ob.pos_xyz[1] - oa.pos_xyz[1]
                dist = math.hypot(dx, dy)
                min_dist = ra + rb + 0.012
                if dist < min_dist:
                    ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (0.0, 1.0)
                    push = min_dist - dist
                    if oa.movable and ob.movable:
                        by_id[id_a] = replace(oa, pos_xyz=(oa.pos_xyz[0] - 0.5 * push * ux, oa.pos_xyz[1] - 0.5 * push * uy, oa.pos_xyz[2]))
                        by_id[id_b] = replace(ob, pos_xyz=(ob.pos_xyz[0] + 0.5 * push * ux, ob.pos_xyz[1] + 0.5 * push * uy, ob.pos_xyz[2]))
                    elif ob.movable:
                        by_id[id_b] = replace(ob, pos_xyz=(ob.pos_xyz[0] + push * ux, ob.pos_xyz[1] + push * uy, ob.pos_xyz[2]))
                    else:
                        by_id[id_a] = replace(oa, pos_xyz=(oa.pos_xyz[0] - push * ux, oa.pos_xyz[1] - push * uy, oa.pos_xyz[2]))

    # Step 4: Seat nested objects cleanly inside their container cavities.
    for obj in objects:
        child = by_id[obj.id]
        if not child.inside_of or child.inside_of not in by_id:
            continue
        parent = by_id[child.inside_of]
        p_floor_z = _container_inner_floor_z(parent)
        c_z = p_floor_z + shape_bottom_offset(child.shape) + 0.001
        cx, cy = _clamp_inside_container(child.pos_xyz[0], child.pos_xyz[1], child.shape, parent)
        by_id[child.id] = replace(child, pos_xyz=(cx, cy, c_z))

    return [by_id[o.id] for o in objects]


def _is_strictly_inside_xy(pos: tuple[float, float, float], child_r: float, cont: ObjectSpec) -> bool:
    dx = pos[0] - cont.pos_xyz[0]
    dy = pos[1] - cont.pos_xyz[1]
    if cont.shape.kind == "hollow_cylinder" and cont.shape.radius is not None:
        return math.hypot(dx, dy) + child_r * 0.5 < cont.shape.radius
    if cont.shape.kind == "hollow_box" and cont.shape.half_extents is not None:
        return abs(dx) < cont.shape.half_extents[0] and abs(dy) < cont.shape.half_extents[1]
    return False


def _effective_xy_footprint(shape: GeomShape) -> float:
    if shape.kind in ("box", "hollow_box") and shape.half_extents is not None:
        return max(shape.half_extents[0], shape.half_extents[1])
    return shape_xy_radius(shape)


def _container_inner_floor_z(parent: ObjectSpec) -> float:
    bottom_z = parent.pos_xyz[2] - shape_bottom_offset(parent.shape)
    t = parent.shape.wall_thickness or 0.006
    return bottom_z + t


def _clamp_inside_container(x: float, y: float, child_shape: GeomShape, parent: ObjectSpec) -> tuple[float, float]:
    px, py, _ = parent.pos_xyz
    cr = shape_xy_radius(child_shape)
    if parent.shape.kind == "hollow_cylinder" and parent.shape.radius is not None:
        t = parent.shape.wall_thickness or 0.006
        max_r = max(0.0, parent.shape.radius - t - cr - 0.004)
        dx, dy = x - px, y - py
        dist = math.hypot(dx, dy)
        if dist > max_r:
            if dist < 1e-6:
                return (px, py)
            scale = max_r / dist
            return (px + dx * scale, py + dy * scale)
        return (x, y)
    if parent.shape.kind == "hollow_box" and parent.shape.half_extents is not None:
        t = parent.shape.wall_thickness or 0.008
        hx, hy, _ = parent.shape.half_extents
        lim_x = max(0.0, hx - t - cr - 0.004)
        lim_y = max(0.0, hy - t - cr - 0.004)
        return (
            min(px + lim_x, max(px - lim_x, x)),
            min(py + lim_y, max(py - lim_y, y)),
        )
    return (px, py)
