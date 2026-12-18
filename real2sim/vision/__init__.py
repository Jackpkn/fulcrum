"""VLM scene extraction, segmentation, and projective 3D grounding."""

from real2sim.vision.detector import (
    GroundingDinoBoxDetector,
    match_detected_box,
    resolve_grounding_dino_dir,
)
from real2sim.vision.geometry_grounder import (
    FittedTableView,
    fit_table_camera_and_homography,
    ground_objects_with_masks,
    render_segmentation_overlay,
    sample_table_rgba,
)
from real2sim.vision.segmenter import GrabCutSegmenter, MobileSamOnnxSegmenter, resolve_mobilesam_paths
from real2sim.vision.vlm_extractor import VlmSceneExtractor

__all__ = [
    "FittedTableView",
    "GrabCutSegmenter",
    "GroundingDinoBoxDetector",
    "MobileSamOnnxSegmenter",
    "VlmSceneExtractor",
    "fit_table_camera_and_homography",
    "ground_objects_with_masks",
    "match_detected_box",
    "render_segmentation_overlay",
    "resolve_grounding_dino_dir",
    "resolve_mobilesam_paths",
    "sample_table_rgba",
]
