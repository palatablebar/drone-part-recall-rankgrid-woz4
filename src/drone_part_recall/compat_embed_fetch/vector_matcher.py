"""Welford online feature standardizer and guarded compatibility vector matcher."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from drone_part_recall.compat_embed_fetch.contracts import (
    DEFAULT_FEATURE_ORDER,
    PartCompatProfile,
    WelfordFeatureStats,
)


class WelfordFeatureScaler:
    """Single-pass Welford mean/variance scaler with zero-variance division guard."""

    def __init__(
        self,
        feature_order: Sequence[str] = DEFAULT_FEATURE_ORDER,
        variance_epsilon: float = 1e-12,
    ) -> None:
        if variance_epsilon <= 0.0:
            raise ValueError("variance_epsilon must be positive")
        self._feature_order = tuple(feature_order)
        self._variance_epsilon = float(variance_epsilon)
        self._stats: list[WelfordFeatureStats] = []
        self._zero_variance_dims: tuple[str, ...] = ()

    @property
    def feature_order(self) -> tuple[str, ...]:
        return self._feature_order

    @property
    def stats(self) -> tuple[WelfordFeatureStats, ...]:
        return tuple(self._stats)

    @property
    def zero_variance_dims(self) -> tuple[str, ...]:
        return self._zero_variance_dims

    def fit(self, profiles: Iterable[PartCompatProfile]) -> tuple[WelfordFeatureStats, ...]:
        """Compute numerically stable per-dimension mean/variance via Welford recurrence."""
        items = list(profiles)
        dim_count = len(self._feature_order)
        counts = [0] * dim_count
        means = [0.0] * dim_count
        m2s = [0.0] * dim_count

        for profile in items:
            for idx, feat in enumerate(self._feature_order):
                raw_val = float(profile.specs.get(feat, 0.0))
                if not math.isfinite(raw_val):
                    raw_val = 0.0
                counts[idx] += 1
                delta = raw_val - means[idx]
                means[idx] += delta / float(counts[idx])
                delta2 = raw_val - means[idx]
                m2s[idx] += delta * delta2

        computed: list[WelfordFeatureStats] = []
        zero_dims: list[str] = []
        for idx, feat in enumerate(self._feature_order):
            n = counts[idx]
            if n <= 1:
                variance = 0.0
            else:
                variance = max(0.0, m2s[idx] / float(n))
            stddev = math.sqrt(variance) if variance > self._variance_epsilon else 0.0
            is_zero = stddev <= self._variance_epsilon
            if is_zero:
                zero_dims.append(feat)
            computed.append(
                WelfordFeatureStats(
                    feature_name=feat,
                    sample_count=n,
                    mean=means[idx],
                    variance=variance,
                    stddev=stddev,
                    zero_variance_masked=is_zero,
                )
            )
        self._stats = computed
        self._zero_variance_dims = tuple(zero_dims)
        return tuple(computed)

    def transform_specs(self, specs: Mapping[str, float]) -> tuple[float, ...]:
        """Standardize feature vector without dividing by zero on constant dimensions."""
        if not self._stats:
            return tuple(0.0 for _ in self._feature_order)
        vector: list[float] = []
        for stat in self._stats:
            raw_val = float(specs.get(stat.feature_name, stat.mean))
            if not math.isfinite(raw_val):
                raw_val = stat.mean
            if stat.zero_variance_masked or stat.stddev <= self._variance_epsilon:
                vector.append(0.0)
            else:
                z_val = (raw_val - stat.mean) / stat.stddev
                vector.append(z_val if math.isfinite(z_val) else 0.0)
        return tuple(vector)


def guarded_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity safely when either standardized vector has zero L2 norm."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = math.fsum(a * b for a, b in zip(vec_a, vec_b))
    norm_a_sq = math.fsum(a * a for a in vec_a)
    norm_b_sq = math.fsum(b * b for b in vec_b)
    if norm_a_sq <= 1e-18 or norm_b_sq <= 1e-18:
        return 0.0
    denom = math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq)
    if denom <= 1e-18 or not math.isfinite(denom):
        return 0.0
    cosine = dot / denom
    return max(-1.0, min(1.0, cosine))


def guarded_distance_affinity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Convert standardized L2 distance into bounded (0, 1] compatibility affinity."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    sq_dist = math.fsum((a - b) ** 2 for a, b in zip(vec_a, vec_b))
    dist = math.sqrt(max(0.0, sq_dist))
    return 1.0 / (1.0 + dist)


class CompatVectorIndex:
    """In-memory standardized hardware specification matcher for agricultural drone parts."""

    def __init__(
        self,
        profiles: Iterable[PartCompatProfile],
        feature_order: Sequence[str] = DEFAULT_FEATURE_ORDER,
        variance_epsilon: float = 1e-12,
    ) -> None:
        self._profiles: list[PartCompatProfile] = list(profiles)
        self._scaler = WelfordFeatureScaler(
            feature_order=feature_order,
            variance_epsilon=variance_epsilon,
        )
        self._scaler.fit(self._profiles)
        self._vectors: list[tuple[float, ...]] = [
            self._scaler.transform_specs(profile.specs) for profile in self._profiles
        ]

    @property
    def profile_count(self) -> int:
        return len(self._profiles)

    @property
    def scaler(self) -> WelfordFeatureScaler:
        return self._scaler

    def score_candidates(
        self,
        airframe_model: str,
        target_specs: Mapping[str, float],
        max_voltage_delta_v: float = 6.0,
    ) -> list[tuple[PartCompatProfile, float, float, float, float]]:
        if not self._profiles:
            return []
        query_vec = self._scaler.transform_specs(target_specs)
        target_voltage = float(target_specs.get("rated_voltage_v", 52.0))
        if not math.isfinite(target_voltage):
            target_voltage = 52.0
        model_norm = airframe_model.strip().lower()

        scored: list[tuple[PartCompatProfile, float, float, float, float]] = []
        for profile, cand_vec in zip(self._profiles, self._vectors):
            cand_voltage = float(profile.specs.get("rated_voltage_v", target_voltage))
            voltage_delta = abs(cand_voltage - target_voltage)
            cosine = guarded_cosine_similarity(query_vec, cand_vec)
            affinity = guarded_distance_affinity(query_vec, cand_vec)
            voltage_bonus = 1.0 if voltage_delta <= 0.5 else max(0.0, 1.0 - voltage_delta / max(max_voltage_delta_v, 1.0))
            model_bonus = 0.15 if (model_norm and any(m.lower() == model_norm for m in profile.airframe_models)) else 0.0
            cosine_unit = 0.5 * (cosine + 1.0)
            compat_score = 0.40 * cosine_unit + 0.35 * affinity + 0.25 * voltage_bonus + model_bonus
            scored.append((profile, cosine, affinity, compat_score, voltage_delta))

        scored.sort(key=lambda item: (-item[3], item[4], item[0].sku))
        return scored
