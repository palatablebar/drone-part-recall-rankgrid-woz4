"""Service facade for M3 multi-channel recall fusion with policy-digest cache invalidation."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from typing import Mapping, Sequence

from drone_part_recall.airframe_term_fetch.contracts import AirframeTermResult
from drone_part_recall.compat_embed_fetch.contracts import CompatEmbedResult
from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.part_channel_merger.contracts import (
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
    ) -> MergedRecallResult:
        """Fuse M1 and M2 outputs under the active firmware gate snapshot."""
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

        return self.merge_raw_channels(
            query_id=query_id,
            channels=channels,
            policy_snapshot=policy_snapshot,
            top_k=top_k,
            use_cache=use_cache,
        )

    def merge_raw_channels(
        self,
        query_id: str,
        channels: Mapping[str, Sequence[ChannelCandidate]],
        policy_snapshot: FirmwareGateSnapshot,
        top_k: int = 10,
        use_cache: bool = True,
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

        fingerprint = self._compute_query_fingerprint(query_id, channels, top_k)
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
            )

        candidates, active_channels, empty_channels, degraded_mode = fuse_calibrated_channels(
            channels=channels,
            config=self._config,
            channel_weights=policy_snapshot.channel_weights,
            top_k=top_k,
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
        )
        if use_cache:
            self._cache[cache_key] = result
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._config.cache_max_entries:
                self._cache.popitem(last=False)
        return result

    @staticmethod
    def _compute_query_fingerprint(
        query_id: str,
        channels: Mapping[str, Sequence[ChannelCandidate]],
        top_k: int,
    ) -> str:
        payload = {
            "query_id": query_id,
            "top_k": top_k,
            "channels": {
                ch: [[c.sku, round(c.raw_score, 8)] for c in items]
                for ch, items in sorted(channels.items())
            },
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]
