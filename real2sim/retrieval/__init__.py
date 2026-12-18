"""Asset and physical-prior retrieval adapters (local catalogs + internet product lookup)."""

from real2sim.retrieval.local_catalog import LocalCatalogRetriever
from real2sim.retrieval.web_catalog import ChainedAssetRetriever, OpenFoodFactsRetriever

__all__ = ["ChainedAssetRetriever", "LocalCatalogRetriever", "OpenFoodFactsRetriever"]
