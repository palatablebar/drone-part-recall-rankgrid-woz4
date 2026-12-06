"""Public data contracts for pilot click exposure IPS debiasing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from drone_part_recall.part_channel_merger.contracts import CategoryCoverageEntry


@dataclass(frozen=True)
class IpsDebiasConfig:
    min_propensity: float = 0.05
    max_ips_weight: float = 12.0
    position_decay_eta: float = 0.65
    debias_blend_alpha: float = 0.35
    terminal_page_size: int = 5
    max_category_share: float = 0.5

    def validate(self) -> None:
        if not (0.0 < self.min_propensity <= 1.0):
            raise ValueError("min_propensity must lie in (0.0, 1.0]")
        if self.max_ips_weight < 1.0:
            raise ValueError("max_ips_weight must be >= 1.0")
        if self.position_decay_eta < 0.0:
            raise ValueError("position_decay_eta must be non-negative")
        if not (0.0 <= self.debias_blend_alpha <= 1.0):
            raise ValueError("debias_blend_alpha must lie in [0.0, 1.0]")
        if self.terminal_page_size < 1:
            raise ValueError("terminal_page_size must be >= 1")
        if not (0.0 < self.max_category_share <= 1.0):
            raise ValueError("max_category_share must lie in (0.0, 1.0]")


@dataclass(frozen=True)
class PilotClickExposureLog:
    sku: str
    position: int
    impressions: int
    clicks: int
    logged_propensity: float | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PilotClickExposureLog":
        raw_prop = raw.get("logged_propensity")
        prop: float | None
        if raw_prop is None:
            prop = None
        else:
            try:
                val = float(raw_prop)
                prop = val if math.isfinite(val) else None
            except (TypeError, ValueError):
                prop = None
        return cls(
            sku=str(raw.get("sku", "")).strip(),
            position=max(1, int(raw.get("position", 1) or 1)),
            impressions=max(0, int(raw.get("impressions", 0) or 0)),
            clicks=max(0, int(raw.get("clicks", 0) or 0)),
            logged_propensity=prop,
        )


@dataclass(frozen=True)
class DebiasedPartCandidate:
    sku: str
    part_name: str
    category: str
    fused_score: float
    raw_ctr: float
    effective_propensity: float
    ips_weight: float
    ips_relevance: float
    final_score: float
    final_rank: int
    rank_delta: int
    compliance_action: str
    warnings: tuple[str, ...] = ()
    is_alternate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "part_name": self.part_name,
            "category": self.category,
            "fused_score": round(self.fused_score, 8),
            "raw_ctr": round(self.raw_ctr, 6),
            "effective_propensity": round(self.effective_propensity, 6),
            "ips_weight": round(self.ips_weight, 6),
            "ips_relevance": round(self.ips_relevance, 6),
            "final_score": round(self.final_score, 8),
            "final_rank": self.final_rank,
            "rank_delta": self.rank_delta,
            "compliance_action": self.compliance_action,
            "warnings": list(self.warnings),
            "is_alternate": self.is_alternate,
        }


@dataclass(frozen=True)
class DebiasedRecallResult:
    query_id: str
    policy_version: int
    config_digest: str
    candidates: tuple[DebiasedPartCandidate, ...] = field(default_factory=tuple)
    snips_utility_estimate: float = 0.0
    clipped_propensity_count: int = 0
    zero_impression_skus: tuple[str, ...] = ()
    requested_categories: tuple[str, ...] = ()
    covered_categories: tuple[str, ...] = ()
    uncovered_categories: tuple[str, ...] = ()
    category_coverage: tuple[CategoryCoverageEntry, ...] = field(default_factory=tuple)
    displaced_alternates: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "policy_version": self.policy_version,
            "config_digest": self.config_digest,
            "candidates": [c.to_dict() for c in self.candidates],
            "snips_utility_estimate": round(self.snips_utility_estimate, 6),
            "clipped_propensity_count": self.clipped_propensity_count,
            "zero_impression_skus": list(self.zero_impression_skus),
            "requested_categories": list(self.requested_categories),
            "covered_categories": list(self.covered_categories),
            "uncovered_categories": list(self.uncovered_categories),
            "category_coverage": [c.to_dict() for c in self.category_coverage],
            "displaced_alternates": list(self.displaced_alternates),
        }
