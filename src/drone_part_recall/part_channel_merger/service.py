"""Service facade for M3 multi-channel recall fusion with policy-digest cache invalidation."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from typing import Mapping, Sequence

from drone_part_recall.airframe_term_fetch.contracts import AirframeTermResult
from drone_part_recall.compat_embed_fetch.contracts import CompatEmbedResult
from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.part_channel_merger.contracts import (
    CategoryCoverageSnapshot,
    ChannelCandidate,
    MergedRecallResult,
    MergerConfig,
)
from drone_part_recall.part_channel_merger.rank_calibrator import fuse_calibrated_channels


class PartChannelMergerService:
    """Fuses M1 BM25 and M2 vector recall channels with digest-aware cache invalidation."""

    def __init__(self, config: MergerConfig | None = None) -> None:
        self._config = config or MergerConfig()
        self._config.validate()
        self._cache: OrderedDict[tuple[str, int, str], MergedRecallResult] = OrderedDict()
        self._last_policy_version: int | None = None
        self._last_config_digest: str | None = None
        self._total_evictions: int = 0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def total_evictions(self) -> int:
        return self._total_evictions

    def invalidate_for_policy(self, snapshot: FirmwareGateSnapshot) -> int:
        """Evict all cached recall outputs whose policy version or digest is stale."""
        stale_keys = [
            key
            for key in self._cache
            if key[1] != snapshot.version or key[2] != snapshot.config_digest
        ]
        for key in stale_keys:
            self._cache.pop(key, None)
        self._last_policy_version = snapshot.version
        self._last_config_digest = snapshot.config_digest
        self._total_evictions += len(stale_keys)
        return len(stale_keys)

    def merge_channel_results(
        self,
        query_id: str,
        bm25_result: AirframeTermResult | None,
        compat_result: CompatEmbedResult | None,
        policy_snapshot: FirmwareGateSnapshot,
        top_k: int = 10,
        use_cache: bool = True,
        requested_categories: Sequence[str] = (),
    ) -> MergedRecallResult:
        """Fuse M1 and M2 outputs under the active firmware gate snapshot.

        When the M2 vector channel reports every dimension as zero-variance, its
        compat scores carry no discriminative evidence, so the channel is fused at
        reduced reliability instead of its nominal full weight.
        """
        channels: dict[str, list[ChannelCandidate]] = {}
        bm25_cands: list[ChannelCandidate] = []
        if bm25_result is not None:
            for hit in bm25_result.hits:
                bm25_cands.append(
                    ChannelCandidate(
                        sku=hit.sku,
                        part_name=hit.part_name,
                        category=hit.category,
                        channel_name=bm25_result.channel_name,
                        raw_score=hit.raw_bm25,
                    )
                )
        channels["airframe_bm25"] = bm25_cands

        compat_cands: list[ChannelCandidate] = []
        if compat_result is not None:
            for hit in compat_result.hits:
                compat_cands.append(
                    ChannelCandidate(
                        sku=hit.sku,
                        part_name=hit.part_name,
                        category=hit.category,
                        channel_name=compat_result.channel_name,
                        raw_score=hit.compat_score,
                    )
                )
        channels["compat_vector"] = compat_cands

        reliability: dict[str, float] | None = None
        if compat_result is not None and self._is_vector_channel_degenerate(compat_result):
            reliability = {
                "compat_vector": self._config.degenerate_channel_reliability,
            }

        return self.merge_raw_channels(
            query_id=query_id,
            channels=channels,
            policy_snapshot=policy_snapshot,
            top_k=top_k,
            use_cache=use_cache,
            channel_reliability=reliability,
            requested_categories=requested_categories,
        )

    def _is_vector_channel_degenerate(self, compat_result: CompatEmbedResult) -> bool:
        """A vector channel is degenerate when every standardized dimension is masked."""
        stats = compat_result.feature_stats
        if not stats:
            return False
        return all(stat.zero_variance_masked for stat in stats)

    def _resolve_channel_reliability(
        self,
        channels: Mapping[str, Sequence[ChannelCandidate]],
        channel_reliability: Mapping[str, float] | None,
    ) -> dict[str, float]:
        """Infer per-channel reliability; degenerate single-score vector columns are down-weighted."""
        weights = dict(self._config.default_channel_reliability)
        if channel_reliability:
            weights.update(dict(channel_reliability))
        compat_items = channels.get("compat_vector") or ()
        finite_scores = {
            round(float(item.raw_score), 12)
            for item in compat_items
            if item.sku and math.isfinite(float(item.raw_score))
        }
        if compat_items and len(finite_scores) <= 1 and "compat_vector" not in (channel_reliability or {}):
            weights["compat_vector"] = self._config.degenerate_channel_reliability
        return weights

    def merge_raw_channels(
        self,
        query_id: str,
        channels: Mapping[str, Sequence[ChannelCandidate]],
        policy_snapshot: FirmwareGateSnapshot,
        top_k: int = 10,
        use_cache: bool = True,
        channel_reliability: Mapping[str, float] | None = None,
        requested_categories: Sequence[str] = (),
    ) -> MergedRecallResult:
        """Merge generic channel candidate lists with policy-version cache isolation."""
        evicted = 0
        if (
            self._last_policy_version is not None
            and (
                self._last_policy_version != policy_snapshot.version
                or self._last_config_digest != policy_snapshot.config_digest
            )
        ):
            evicted = self.invalidate_for_policy(policy_snapshot)
        else:
            self._last_policy_version = policy_snapshot.version
            self._last_config_digest = policy_snapshot.config_digest

        reliability = self._resolve_channel_reliability(channels, channel_reliability)
        requested = tuple(dict.fromkeys(str(c) for c in requested_categories if str(c)))
        fingerprint = self._compute_query_fingerprint(query_id, channels, top_k, reliability, requested)
        cache_key = (fingerprint, policy_snapshot.version, policy_snapshot.config_digest)

        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            self._cache.move_to_end(cache_key)
            return MergedRecallResult(
                query_id=cached.query_id,
                policy_version=cached.policy_version,
                config_digest=cached.config_digest,
                candidates=cached.candidates,
                active_channels=cached.active_channels,
                empty_channels=cached.empty_channels,
                degraded_mode=cached.degraded_mode,
                cache_hit=True,
                evicted_stale_entries=evicted,
                channel_reliability=cached.channel_reliability,
                category_coverage=cached.category_coverage,
            )

        (
            candidates,
            active_channels,
            empty_channels,
            degraded_mode,
            used_reliability,
        ) = fuse_calibrated_channels(
            channels=channels,
            config=self._config,
            channel_weights=policy_snapshot.channel_weights,
            top_k=top_k,
            channel_reliability=reliability,
            requested_categories=requested,
        )
        coverage = self._compute_category_coverage(
            channels=channels,
            candidates=candidates,
            active_channels=active_channels,
        )
        result = MergedRecallResult(
            query_id=query_id,
            policy_version=policy_snapshot.version,
            config_digest=policy_snapshot.config_digest,
            candidates=tuple(candidates),
            active_channels=active_channels,
            empty_channels=empty_channels,
            degraded_mode=degraded_mode,
            cache_hit=False,
            evicted_stale_entries=evicted,
            channel_reliability=used_reliability,
            category_coverage=coverage,
        )
        if use_cache:
            self._cache[cache_key] = result
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._config.cache_max_entries:
                self._cache.popitem(last=False)
        return result

    def _compute_category_coverage(
        self,
        channels: Mapping[str, Sequence[ChannelCandidate]],
        candidates: Sequence,
        active_channels: Sequence[str],
    ) -> tuple[CategoryCoverageSnapshot, ...]:
        """Summarize how many distinct categories each channel and the merged page covers."""
        recalled_categories: dict[str, set[str]] = {}
        for ch_name, items in channels.items():
            recalled_categories[ch_name] = {item.category for item in items if item.category and item.sku}
        merged_front = {cand.category for cand in candidates if cand.category}
        rows: list[CategoryCoverageSnapshot] = []
        front_categories = sorted(merged_front)
        for ch_name in sorted(channels.keys()):
            ch_cats = sorted(recalled_categories.get(ch_name, set()))
            rows.append(
                CategoryCoverageSnapshot(
                    channel_name=ch_name,
                    distinct_category_count=len(ch_cats),
                    categories=tuple(ch_cats),
                    contributes_active_channel=ch_name in active_channels,
                    merged_front_categories=tuple(front_categories),
                )
            )
        return tuple(rows)

    @staticmethod
    def _compute_query_fingerprint(
        query_id: str,
        channels: Mapping[str, Sequence[ChannelCandidate]],
        top_k: int,
        channel_reliability: Mapping[str, float] | None = None,
        requested_categories: Sequence[str] = (),
    ) -> str:
        payload = {
            "query_id": query_id,
            "top_k": top_k,
            "channels": {
                ch: [[c.sku, c.category, round(c.raw_score, 8)] for c in items]
                for ch, items in sorted(channels.items())
            },
            "channel_reliability": {
                ch: round(float(val), 8)
                for ch, val in sorted((channel_reliability or {}).items())
            },
            "requested_categories": list(requested_categories),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]
