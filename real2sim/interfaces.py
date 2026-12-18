"""SOLID Protocols / interfaces separating vision extraction, asset retrieval, compiling, and sim execution."""

from __future__ import annotations

from typing import Protocol, Sequence

from real2sim.models import DraftObject, DraftScene, RetrievedAsset, SceneSpec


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
