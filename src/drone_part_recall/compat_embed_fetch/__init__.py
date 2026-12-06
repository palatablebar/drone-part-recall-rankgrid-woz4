"""M2: Mechanical interface and voltage compatibility vector retrieval with Welford scaling."""

from __future__ import annotations

from drone_part_recall.compat_embed_fetch.contracts import (
    DEFAULT_FEATURE_ORDER,
    CompatEmbedHit,
    CompatEmbedQuery,
    CompatEmbedResult,
    PartCompatProfile,
    WelfordFeatureStats,
)
from drone_part_recall.compat_embed_fetch.service import CompatEmbedFetchService

__all__ = [
    "CompatEmbedFetchService",
    "CompatEmbedHit",
    "CompatEmbedQuery",
    "CompatEmbedResult",
    "DEFAULT_FEATURE_ORDER",
    "PartCompatProfile",
    "WelfordFeatureStats",
]
