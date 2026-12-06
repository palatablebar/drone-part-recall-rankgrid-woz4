"""Public data contracts for multi-channel drone spare-part recall fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MergerConfig:
    rrf_k: int = 60
    quantile_weight: float = 0.55
    rrf_weight: float = 0.45
    default_channel_weights: dict[str, float] = field(
        default_factory=lambda: {"airframe_bm25": 0.52, "compat_vector": 0.48}
    )
    cache_max_entries: int = 256
    default_channel_reliability: dict[str, float] = field(
        default_factory=lambda: {"airframe_bm25": 1.0, "compat_vector": 1.0}
    )
    degenerate_channel_reliability: float = 0.25
    enable_category_coverage: bool = True
    max_category_share: float = 0.5

    def validate(self) -> None:
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if self.quantile_weight < 0.0 or self.rrf_weight < 0.0:
            raise ValueError("fusion weights must be non-negative")
        if (self.quantile_weight + self.rrf_weight) <= 0.0:
            raise ValueError("sum of quantile_weight and rrf_weight must be positive")
        if self.cache_max_entries < 1:
            raise ValueError("cache_max_entries must be >= 1")
        if not (0.0 < self.degenerate_channel_reliability <= 1.0):
            raise ValueError("degenerate_channel_reliability must lie in (0.0, 1.0]")
        if not (0.0 < self.max_category_share <= 1.0):
            raise ValueError("max_category_share must lie in (0.0, 1.0]")


@dataclass(frozen=True)
class ChannelCandidate:
    sku: str
    part_name: str
    category: str
    channel_name: str
    raw_score: float


@dataclass(frozen=True)
class MergedPartCandidate:
    sku: str
    part_name: str
    category: str
    fused_score: float
    fused_rank: int
    channel_raw_scores: dict[str, float]
    channel_quantiles: dict[str, float]
    channel_rrf_scores: dict[str, float]
    source_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "part_name": self.part_name,
            "category": self.category,
            "fused_score": round(self.fused_score, 8),
            "fused_rank": self.fused_rank,
            "channel_raw_scores": {k: round(v, 6) for k, v in sorted(self.channel_raw_scores.items())},
            "channel_quantiles": {k: round(v, 6) for k, v in sorted(self.channel_quantiles.items())},
            "channel_rrf_scores": {k: round(v, 6) for k, v in sorted(self.channel_rrf_scores.items())},
            "source_channels": list(self.source_channels),
        }


@dataclass(frozen=True)
class CategoryCoverageSnapshot:
    channel_name: str
    distinct_category_count: int
    categories: tuple[str, ...]
    contributes_active_channel: bool
    merged_front_categories: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_name": self.channel_name,
            "distinct_category_count": self.distinct_category_count,
            "categories": list(self.categories),
            "contributes_active_channel": self.contributes_active_channel,
            "merged_front_categories": list(self.merged_front_categories),
        }


@dataclass(frozen=True)
class MergedRecallResult:
    query_id: str
    policy_version: int
    config_digest: str
    candidates: tuple[MergedPartCandidate, ...] = field(default_factory=tuple)
    active_channels: tuple[str, ...] = field(default_factory=tuple)
    empty_channels: tuple[str, ...] = field(default_factory=tuple)
    degraded_mode: str = "normal"
    cache_hit: bool = False
    evicted_stale_entries: int = 0
    channel_reliability: dict[str, float] = field(default_factory=dict)
    category_coverage: tuple[CategoryCoverageSnapshot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "policy_version": self.policy_version,
            "config_digest": self.config_digest,
            "candidates": [c.to_dict() for c in self.candidates],
            "active_channels": list(self.active_channels),
            "empty_channels": list(self.empty_channels),
            "degraded_mode": self.degraded_mode,
            "cache_hit": self.cache_hit,
            "evicted_stale_entries": self.evicted_stale_entries,
            "channel_reliability": {k: round(v, 6) for k, v in sorted(self.channel_reliability.items())},
            "category_coverage": [c.to_dict() for c in self.category_coverage],
        }


@dataclass(frozen=True)
class CategoryCoverageEntry:
    category: str
    front_count: int
    total_count: int
    requested: bool
    share: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "front_count": self.front_count,
            "total_count": self.total_count,
            "requested": self.requested,
            "share": round(self.share, 6),
        }
