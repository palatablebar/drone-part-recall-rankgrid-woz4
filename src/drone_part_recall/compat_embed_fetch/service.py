"""Service facade for M2 mechanical/electrical compatibility vector retrieval."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from drone_part_recall.compat_embed_fetch.contracts import (
    DEFAULT_FEATURE_ORDER,
    CompatEmbedHit,
    CompatEmbedQuery,
    CompatEmbedResult,
    PartCompatProfile,
    WelfordFeatureStats,
)
from drone_part_recall.compat_embed_fetch.vector_matcher import (
    CompatVectorIndex,
    WelfordFeatureScaler,
)


class CompatEmbedFetchService:
    """Builds and queries Welford-standardized hardware compatibility vectors."""

    CHANNEL_NAME = "compat_vector"

    def __init__(
        self,
        profiles: Iterable[PartCompatProfile] = (),
        feature_order: Sequence[str] = DEFAULT_FEATURE_ORDER,
        variance_epsilon: float = 1e-12,
    ) -> None:
        self._feature_order = tuple(feature_order)
        self._variance_epsilon = float(variance_epsilon)
        self._profiles: list[PartCompatProfile] = list(profiles)
        self._index = CompatVectorIndex(
            profiles=self._profiles,
            feature_order=self._feature_order,
            variance_epsilon=self._variance_epsilon,
        )

    @property
    def profile_count(self) -> int:
        return self._index.profile_count

    @property
    def feature_stats(self) -> tuple[WelfordFeatureStats, ...]:
        return self._index.scaler.stats

    @property
    def zero_variance_dims(self) -> tuple[str, ...]:
        return self._index.scaler.zero_variance_dims

    def rebuild_index(self, profiles: Iterable[PartCompatProfile]) -> int:
        self._profiles = list(profiles)
        self._index = CompatVectorIndex(
            profiles=self._profiles,
            feature_order=self._feature_order,
            variance_epsilon=self._variance_epsilon,
        )
        return self._index.profile_count

    def search(self, query: CompatEmbedQuery) -> CompatEmbedResult:
        if query.top_k <= 0 or self._index.profile_count == 0:
            return CompatEmbedResult(
                query_id=query.query_id,
                channel_name=self.CHANNEL_NAME,
                hits=(),
                feature_stats=self._index.scaler.stats,
                zero_variance_dims=self._index.scaler.zero_variance_dims,
            )

        scored = self._index.score_candidates(
            airframe_model=query.airframe_model,
            target_specs=query.target_specs,
            max_voltage_delta_v=query.max_voltage_delta_v,
        )
        hits: list[CompatEmbedHit] = []
        for rank_idx, (profile, cosine, affinity, score, volt_delta) in enumerate(
            scored[: query.top_k],
            start=1,
        ):
            hits.append(
                CompatEmbedHit(
                    sku=profile.sku,
                    part_name=profile.part_name,
                    category=profile.category,
                    cosine_similarity=cosine,
                    distance_affinity=affinity,
                    compat_score=score,
                    voltage_delta_v=volt_delta,
                    rank=rank_idx,
                )
            )
        return CompatEmbedResult(
            query_id=query.query_id,
            channel_name=self.CHANNEL_NAME,
            hits=tuple(hits),
            feature_stats=self._index.scaler.stats,
            zero_variance_dims=self._index.scaler.zero_variance_dims,
        )

    def inspect_welford_standardization(
        self,
        raw_vectors: Sequence[Mapping[str, float]],
    ) -> tuple[tuple[WelfordFeatureStats, ...], list[tuple[float, ...]]]:
        """Public helper for inspecting Welford standardization on arbitrary spec batches."""
        temp_profiles = [
            PartCompatProfile(
                sku=f"PROBE-{idx}",
                part_name=f"Probe-{idx}",
                category="probe",
                airframe_models=(),
                specs=dict(vec),
            )
            for idx, vec in enumerate(raw_vectors)
        ]
        scaler = WelfordFeatureScaler(
            feature_order=self._feature_order,
            variance_epsilon=self._variance_epsilon,
        )
        stats = scaler.fit(temp_profiles)
        transformed = [scaler.transform_specs(vec) for vec in raw_vectors]
        return stats, transformed
