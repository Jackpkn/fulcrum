"""Internet product & physical spec retrieval via pluggable HTTP JSON fetcher."""

from __future__ import annotations

import json
import re
from typing import Any
import urllib.parse
import urllib.request

from real2sim.interfaces import AssetRetriever, HttpJsonFetcher
from real2sim.models import (
    DraftObject,
    GeomShape,
    Interval,
    OpticalMaterial,
    PhysicsBand,
    RetrievedAsset,
)


class UrllibJsonFetcher:
    """Default HTTPS JSON client with explicit timeouts (no silent retries or fake outputs)."""

    def __init__(self, timeout_s: float = 8.0) -> None:
        self._timeout_s = float(timeout_s)

    def fetch_json(self, url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": "fulcrum-real2sim/0.1"})
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} for {url}")
            return json.loads(resp.read().decode("utf-8"))


class OpenFoodFactsRetriever(AssetRetriever):
    """Queries live product weights & reference photos by product name (`world.openfoodfacts.org`)."""

    def __init__(self, fetcher: HttpJsonFetcher | None = None) -> None:
        self._fetcher = fetcher or UrllibJsonFetcher()

    def retrieve(self, draft: DraftObject) -> RetrievedAsset | None:
        query = draft.query.strip()
        if not query:
            return None
        url = (
            "https://world.openfoodfacts.org/cgi/search.pl?"
            + urllib.parse.urlencode({"search_terms": query, "search_simple": 1, "action": "process", "json": 1, "page_size": 3})
        )
        data = self._fetcher.fetch_json(url)
        for product in data.get("products") or []:
            grams = _parse_quantity_grams(str(product.get("quantity") or ""))
            if grams is None:
                continue
            mass_kg = max(0.02, grams / 1000.0)
            refs = tuple(
                str(product[k])
                for k in ("image_front_url", "image_url")
                if isinstance(product.get(k), str) and product[k].startswith("http")
            )
            q_low = query.lower()
            shape = draft.suggested_shape
            mat = draft.suggested_material
            rgba = None
            if shape is None:
                if "bottle" in q_low:
                    shape = GeomShape(
                        kind="bottle",
                        body_radius=0.034,
                        body_half_height=0.068,
                        neck_radius=0.014,
                        neck_half_height=0.028,
                    )
                    if mat is None:
                        is_glass = "glass" in q_low
                        mat = OpticalMaterial(
                            kind="glass" if is_glass else "clear_plastic",
                            specular=0.92,
                            shininess=0.88,
                            max_safe_force_n=18.0 if is_glass else 25.0,
                        )
                        rgba = (0.74, 0.88, 0.96, 0.48)
                elif "jar" in q_low:
                    shape = GeomShape(
                        kind="hollow_cylinder",
                        radius=0.044,
                        half_height=0.055,
                        wall_thickness=0.006,
                        segments=12,
                    )
                    if mat is None:
                        mat = OpticalMaterial(
                            kind="glass",
                            specular=0.95,
                            shininess=0.92,
                            max_safe_force_n=15.0,
                        )
                        rgba = (0.82, 0.94, 0.98, 0.42)
                else:
                    shape = GeomShape(kind="cylinder", radius=0.036, half_height=0.055)
            return RetrievedAsset(
                canonical_name=str(product.get("product_name") or query),
                shape=shape,
                physics=PhysicsBand(
                    mass_kg=Interval(max(0.015, 0.7 * mass_kg), 1.25 * mass_kg),
                    friction=Interval(0.18, 0.42)
                    if (mat and mat.kind in ("glass", "clear_plastic"))
                    else Interval(0.28, 0.78),
                    pose_jitter_xy_m=0.02,
                    yaw_jitter_rad=0.4,
                ),
                movable=True,
                material=mat,
                rgba=rgba,
                reference_urls=refs,
                source="openfoodfacts_web",
            )
        return None


class ChainedAssetRetriever(AssetRetriever):
    """Tries retrievers in priority order (e.g. local catalog -> live internet -> VLM draft prior)."""

    def __init__(self, retrievers: list[AssetRetriever]) -> None:
        if not retrievers:
            raise ValueError("ChainedAssetRetriever requires at least one retriever")
        self._retrievers = list(retrievers)

    def retrieve(self, draft: DraftObject) -> RetrievedAsset | None:
        for retriever in self._retrievers:
            found = retriever.retrieve(draft)
            if found is not None:
                return found
        return None


def _parse_quantity_grams(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(kg|g|ml|l)\b", text.lower())
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "kg":
        return val * 1000.0
    if unit == "l":
        return val * 1000.0
    return val
