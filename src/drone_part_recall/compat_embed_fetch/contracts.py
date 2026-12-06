"""Public data contracts for mechanical/electrical compatibility vector retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

DEFAULT_FEATURE_ORDER: tuple[str, ...] = (
    "rated_voltage_v",
    "max_current_a",
    "mount_pitch_mm",
    "shaft_diameter_mm",
    "flow_rate_lpm",
    "connector_pins",
    "pwm_freq_hz",
    "ip_rating_code",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


@dataclass(frozen=True)
class PartCompatProfile:
    sku: str
    part_name: str
    category: str
    airframe_models: tuple[str, ...]
    specs: dict[str, float]
    min_firmware: str = "00.00.0000"
    max_firmware: str = "99.99.9999"

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        feature_order: Sequence[str] = DEFAULT_FEATURE_ORDER,
    ) -> "PartCompatProfile":
        raw_specs = raw.get("specs") or {}
        specs = {name: _safe_float(raw_specs.get(name, 0.0)) for name in feature_order}
        models = tuple(str(m).strip() for m in (raw.get("airframe_models") or ()) if str(m).strip())
        return cls(
            sku=str(raw.get("sku", "")).strip(),
            part_name=str(raw.get("part_name", "")).strip(),
            category=str(raw.get("category", "general")).strip(),
            airframe_models=models,
            specs=specs,
            min_firmware=str(raw.get("min_firmware", "00.00.0000")).strip(),
            max_firmware=str(raw.get("max_firmware", "99.99.9999")).strip(),
        )


@dataclass(frozen=True)
class WelfordFeatureStats:
    feature_name: str
    sample_count: int
    mean: float
    variance: float
    stddev: float
    zero_variance_masked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "sample_count": self.sample_count,
            "mean": round(self.mean, 6),
            "variance": round(self.variance, 8),
            "stddev": round(self.stddev, 8),
            "zero_variance_masked": self.zero_variance_masked,
        }


@dataclass(frozen=True)
class CompatEmbedQuery:
    query_id: str
    airframe_model: str
    target_specs: dict[str, float]
    top_k: int = 10
    max_voltage_delta_v: float = 6.0


@dataclass(frozen=True)
class CompatEmbedHit:
    sku: str
    part_name: str
    category: str
    cosine_similarity: float
    distance_affinity: float
    compat_score: float
    voltage_delta_v: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "part_name": self.part_name,
            "category": self.category,
            "cosine_similarity": round(self.cosine_similarity, 6),
            "distance_affinity": round(self.distance_affinity, 6),
            "compat_score": round(self.compat_score, 6),
            "voltage_delta_v": round(self.voltage_delta_v, 4),
            "rank": self.rank,
        }


@dataclass(frozen=True)
class CompatEmbedResult:
    query_id: str
    channel_name: str
    hits: tuple[CompatEmbedHit, ...] = field(default_factory=tuple)
    feature_stats: tuple[WelfordFeatureStats, ...] = field(default_factory=tuple)
    zero_variance_dims: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "channel_name": self.channel_name,
            "hits": [hit.to_dict() for hit in self.hits],
            "feature_stats": [st.to_dict() for st in self.feature_stats],
            "zero_variance_dims": list(self.zero_variance_dims),
        }
