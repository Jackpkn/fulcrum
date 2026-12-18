"""SOLID Protocols / interfaces separating vision extraction, asset retrieval, compiling, and sim execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence

from real2sim.models import DraftObject, DraftScene, RetrievedAsset, SceneSpec

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class DetectedBox2D:
    label: str
    score: float
    box_norm_xyxy: tuple[float, float, float, float]


class BoxDetector(Protocol):
    """Detects pixel-tight normalized [0, 1] bounding boxes from text object queries."""

    def detect_boxes(
        self,
        rgb: np.ndarray,
        queries: Sequence[str],
    ) -> list[DetectedBox2D]: ...


class PixelSegmenter(Protocol):
    """Segments 2D bounding boxes on an RGB frame into per-object boolean foreground masks."""

    def segment_boxes(
        self,
        rgb: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[np.ndarray]: ...


class SceneExtractor(Protocol):
    """Extracts a `DraftScene` (support plane + draft objects) from RGB views and optional instruction."""

    def extract(self, images_b64: Sequence[tuple[str, str]], hint: str = "") -> DraftScene: ...


class AssetRetriever(Protocol):
    """Resolves a semantic `DraftObject` to realistic 3D geometry, backside/articulation, and physical bounds."""

    def retrieve(self, draft: DraftObject) -> RetrievedAsset | None: ...


class SceneCompiler(Protocol):
    """Compiles a `SceneSpec` + optional random seed into MuJoCo MJCF XML."""

    def compile_xml(self, spec: SceneSpec, *, seed: int | None = None) -> str: ...
    def sample_variant_json(self, spec: SceneSpec, seed: int) -> str: ...


class HttpJsonFetcher(Protocol):
    """Minimal HTTP JSON fetch abstraction for testable web/product metadata retrieval."""

    def fetch_json(self, url: str) -> dict: ...
