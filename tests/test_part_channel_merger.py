"""Unit tests for M3 part_channel_merger covering , , and ."""

from __future__ import annotations

import unittest

from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.part_channel_merger import (
    ChannelCandidate,
    MergerConfig,
    PartChannelMergerService,
)
from drone_part_recall.part_channel_merger.rank_calibrator import calibrate_channel_scores


def _snapshot(version: int, digest: str) -> FirmwareGateSnapshot:
    return FirmwareGateSnapshot(
        policy_key="ag-drone-compat-default",
        version=version,
        config_digest=digest,
        airframe_firmware_rules={},
        banned_mod_skus=(),
        airspace_ban_rules=(),
        channel_weights={"airframe_bm25": 0.52, "compat_vector": 0.48},
    )


class TestPartChannelMerger(unittest.TestCase):
    def test_positive_affine_rescaling_preserves_exact_fused_ranking(self) -> None:
        """Scaling BM25 scores by 10000x + 500 produces identical fused scores & ranks."""
        svc = PartChannelMergerService(MergerConfig())
        snap = _snapshot(1, "digest-v1")

        bm25_base = [
            ChannelCandidate("SKU-A", "喷头A", "nozzle", "airframe_bm25", 12.0),
            ChannelCandidate("SKU-B", "电调B", "esc", "airframe_bm25", 8.5),
            ChannelCandidate("SKU-C", "桨叶C", "blade", "airframe_bm25", 4.0),
        ]
        bm25_rescaled = [
            ChannelCandidate(c.sku, c.part_name, c.category, c.channel_name, c.raw_score * 10000.0 + 500.0)
            for c in bm25_base
        ]
        vec_channel = [
            ChannelCandidate("SKU-B", "电调B", "esc", "compat_vector", 0.96),
            ChannelCandidate("SKU-C", "桨叶C", "blade", "compat_vector", 0.88),
            ChannelCandidate("SKU-A", "喷头A", "nozzle", "compat_vector", 0.72),
        ]

        # Anti-naive verification: naive linear weighted sum flips completely under 10000x scaling
        naive_base_a = 0.52 * 12.0 + 0.48 * 0.72
        naive_base_b = 0.52 * 8.5 + 0.48 * 0.96
        naive_scaled_a = 0.52 * (12.0 * 10000.0 + 500.0) + 0.48 * 0.72
        naive_scaled_b = 0.52 * (8.5 * 10000.0 + 500.0) + 0.48 * 0.96
        self.assertGreater(naive_scaled_a - naive_scaled_b, (naive_base_a - naive_base_b) * 1000.0)

        res_base = svc.merge_raw_channels(
            "Q-SCALE", {"airframe_bm25": bm25_base, "compat_vector": vec_channel}, snap, use_cache=False
        )
        res_scaled = svc.merge_raw_channels(
            "Q-SCALE", {"airframe_bm25": bm25_rescaled, "compat_vector": vec_channel}, snap, use_cache=False
        )
        self.assertEqual([c.sku for c in res_base.candidates], [c.sku for c in res_scaled.candidates])
        for c1, c2 in zip(res_base.candidates, res_scaled.candidates):
            self.assertAlmostEqual(c1.fused_score, c2.fused_score, places=10)

    def test_both_channels_empty_degrades_safely_without_exception(self) -> None:
        """Empty channels return well-typed empty_recall result without ValueError/ZeroDivisionError."""
        svc = PartChannelMergerService()
        snap = _snapshot(1, "digest-v1")
        res = svc.merge_raw_channels(
            "Q-EMPTY",
            {"airframe_bm25": [], "compat_vector": []},
            snap,
        )
        self.assertEqual(res.candidates, ())
        self.assertEqual(res.degraded_mode, "empty_recall")
        self.assertEqual(res.empty_channels, ("airframe_bm25", "compat_vector"))

    def test_single_channel_empty_falls_back_gracefully(self) -> None:
        """When lexical channel is empty, vector channel alone produces valid ranked output."""
        svc = PartChannelMergerService()
        snap = _snapshot(1, "digest-v1")
        vec_only = [
            ChannelCandidate("SKU-V1", "电调V1", "esc", "compat_vector", 0.91),
            ChannelCandidate("SKU-V2", "喷头V2", "nozzle", "compat_vector", 0.78),
        ]
        res = svc.merge_raw_channels(
            "Q-SINGLE",
            {"airframe_bm25": [], "compat_vector": vec_only},
            snap,
        )
        self.assertEqual(res.degraded_mode, "single_channel_fallback")
        self.assertEqual(res.empty_channels, ("airframe_bm25",))
        self.assertEqual(res.active_channels, ("compat_vector",))
        self.assertEqual([c.sku for c in res.candidates], ["SKU-V1", "SKU-V2"])

    def test_policy_digest_bump_invalidates_stale_merged_cache(self) -> None:
        """Upgrading FirmwareGateSnapshot evicts stale M3 cache entries immediately."""
        svc = PartChannelMergerService()
        snap_v1 = _snapshot(1, "digest-v1")
        snap_v2 = _snapshot(2, "digest-v2")
        channels = {
            "airframe_bm25": [ChannelCandidate("SKU-A", "喷头A", "nozzle", "airframe_bm25", 10.0)],
            "compat_vector": [ChannelCandidate("SKU-A", "喷头A", "nozzle", "compat_vector", 0.9)],
        }
        first = svc.merge_raw_channels("Q-CACHE", channels, snap_v1, use_cache=True)
        second = svc.merge_raw_channels("Q-CACHE", channels, snap_v1, use_cache=True)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(svc.cache_size, 1)

        third = svc.merge_raw_channels("Q-CACHE", channels, snap_v2, use_cache=True)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.policy_version, 2)
        self.assertEqual(third.evicted_stale_entries, 1)
        self.assertEqual(svc.total_evictions, 1)

    def test_tie_aware_midpoint_quantile_assigns_equal_scores_to_ties(self) -> None:
        cands = [
            ChannelCandidate("SKU-1", "A", "esc", "airframe_bm25", 10.0),
            ChannelCandidate("SKU-2", "B", "esc", "airframe_bm25", 10.0),
            ChannelCandidate("SKU-3", "C", "esc", "airframe_bm25", 5.0),
        ]
        cal = calibrate_channel_scores(cands, rrf_k=60)
        self.assertAlmostEqual(cal["SKU-1"][1], cal["SKU-2"][1], places=10)
        self.assertGreater(cal["SKU-1"][1], cal["SKU-3"][1])

    def test_non_finite_scores_dropped_safely_during_calibration(self) -> None:
        cands = [
            ChannelCandidate("SKU-NAN", "Bad", "esc", "airframe_bm25", float("nan")),
            ChannelCandidate("SKU-OK", "Good", "esc", "airframe_bm25", 3.5),
        ]
        cal = calibrate_channel_scores(cands, rrf_k=60)
        self.assertNotIn("SKU-NAN", cal)
        self.assertIn("SKU-OK", cal)


if __name__ == "__main__":
    unittest.main()
