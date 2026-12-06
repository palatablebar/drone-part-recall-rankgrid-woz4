"""Public data contracts for airframe lexical BM25 spare-part recall."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Bm25HyperParams:
    k1: float = 1.5
    b: float = 0.75
    softmax_temperature: float = 1.0
    max_score_cap: float = 1_000_000.0
    title_weight: float = 2.2
    model_weight: float = 2.6
    category_weight: float = 1.4
    description_weight: float = 1.0

    def validate(self) -> None:
        if self.k1 < 0.0:
            raise ValueError("k1 must be non-negative")
        if not (0.0 <= self.b <= 1.0):
            raise ValueError("b must lie in [0.0, 1.0]")
        if self.softmax_temperature <= 0.0:
            raise ValueError("softmax_temperature must be positive")
        if self.max_score_cap <= 0.0:
            raise ValueError("max_score_cap must be positive")


@dataclass(frozen=True)
class AirframePartDocument:
    sku: str
    part_name: str
    category: str
    airframe_models: tuple[str, ...]
    description: str
    min_firmware: str = "00.00.0000"
    max_firmware: str = "99.99.9999"
    mod_tags: tuple[str, ...] = ()
    is_banned_mod: bool = False
    manual_boost: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AirframePartDocument":
        models_raw = raw.get("airframe_models") or ()
        tags_raw = raw.get("mod_tags") or ()
        return cls(
            sku=str(raw.get("sku", "")).strip(),
            part_name=str(raw.get("part_name", "")).strip(),
            category=str(raw.get("category", "general")).strip(),
            airframe_models=tuple(str(m).strip() for m in models_raw if str(m).strip()),
            description=str(raw.get("description", "")).strip(),
            min_firmware=str(raw.get("min_firmware", "00.00.0000")).strip(),
            max_firmware=str(raw.get("max_firmware", "99.99.9999")).strip(),
            mod_tags=tuple(str(t).strip() for t in tags_raw if str(t).strip()),
            is_banned_mod=bool(raw.get("is_banned_mod", False)),
            manual_boost=float(raw.get("manual_boost", 0.0) or 0.0),
        )


@dataclass(frozen=True)
class AirframeTermQuery:
    query_id: str
    query_text: str
    airframe_model: str
    top_k: int = 10
    prefer_exact_model: bool = True


@dataclass(frozen=True)
class AirframeTermHit:
    sku: str
    part_name: str
    category: str
    raw_bm25: float
    stable_prob: float
    stable_sigmoid: float
    rank: int
    matched_terms: tuple[str, ...] = ()
    airframe_matched: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "part_name": self.part_name,
            "category": self.category,
            "raw_bm25": round(self.raw_bm25, 6),
            "stable_prob": round(self.stable_prob, 8),
            "stable_sigmoid": round(self.stable_sigmoid, 8),
            "rank": self.rank,
            "matched_terms": list(self.matched_terms),
            "airframe_matched": self.airframe_matched,
        }


@dataclass(frozen=True)
class AirframeTermResult:
    query_id: str
    channel_name: str
    hits: tuple[AirframeTermHit, ...] = field(default_factory=tuple)
    query_tokens: tuple[str, ...] = field(default_factory=tuple)
    sanitized_extreme_count: int = 0
    probability_sum: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "channel_name": self.channel_name,
            "hits": [hit.to_dict() for hit in self.hits],
            "query_tokens": list(self.query_tokens),
            "sanitized_extreme_count": self.sanitized_extreme_count,
            "probability_sum": round(self.probability_sum, 8),
        }
