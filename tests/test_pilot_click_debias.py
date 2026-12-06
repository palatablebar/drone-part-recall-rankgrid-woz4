"""Unit tests for M5 pilot_click_debias IPS position-bias estimator."""

from __future__ import annotations

import math
import unittest

from drone_part_recall.airspace_mod_blocker.contracts import (
    AirspaceBlockResult,
    ApprovedPartCandidate,
)
from drone_part_recall.pilot_click_debias import (
    IpsDebiasConfig,
    PilotClickDebiasService,
    PilotClickExposureLog,
)
from drone_part_recall.pilot_click_debias.ips_estimator import (
    estimate_position_propensity,
    resolve_clipped_propensity,
)


def _approved_block() -> AirspaceBlockResult:
    return AirspaceBlockResult(
        query_id="Q-M5-01",
        airframe_model="T50",
        firmware_version="01.04.0200",
        airspace_zone="HEILONGJIANG-NORTH",
        policy_version=1,
        config_digest="digest-v1",
        evaluated_at="2026-06-15T06:30:00Z",
        approved_parts=(
            ApprovedPartCandidate("SKU-TOP1", "首屏件", "nozzle", 0.80, 1, ("airframe_bm25",), "ALLOW", "R1"),
            ApprovedPartCandidate("SKU-LOW4", "低位高点击件", "esc", 0.78, 2, ("compat_vector",), "ALLOW", "R1"),
        ),
        blocked_tickets=(),
        input_candidate_count=2,
    )


class TestPilotClickDebias(unittest.TestCase):
    def test_ips_promotes_underexposed_lower_position_high_ctr_part(self) -> None:
        svc = PilotClickDebiasService(IpsDebiasConfig(debias_blend_alpha=0.45))
        logs = (
            PilotClickExposureLog("SKU-TOP1", position=1, impressions=200, clicks=36, logged_propensity=0.95),
            PilotClickExposureLog("SKU-LOW4", position=5, impressions=120, clicks=30, logged_propensity=0.18),
        )
        res = svc.debias_approved_parts(_approved_block(), logs)
        self.assertEqual(len(res.candidates), 2)
        self.assertEqual(res.candidates[0].sku, "SKU-LOW4")
        self.assertGreater(res.candidates[0].ips_relevance, res.candidates[1].ips_relevance)
        self.assertEqual(res.candidates[0].rank_delta, 1)

    def test_propensity_clipping_and_max_ips_weight_guard_extreme_logs(self) -> None:
        cfg = IpsDebiasConfig(min_propensity=0.05, max_ips_weight=10.0)
        prop_tiny, w_tiny, clipped_tiny = resolve_clipped_propensity(
            PilotClickExposureLog("SKU-X", position=20, impressions=50, clicks=5, logged_propensity=0.001),
            cfg,
        )
        self.assertAlmostEqual(prop_tiny, 0.05, places=9)
        self.assertAlmostEqual(w_tiny, 10.0, places=9)
        self.assertTrue(clipped_tiny)

        prop_neg, w_neg, clipped_neg = resolve_clipped_propensity(
            PilotClickExposureLog("SKU-Y", position=4, impressions=50, clicks=5, logged_propensity=-0.5),
            cfg,
        )
        self.assertGreaterEqual(prop_neg, 0.05)
        self.assertLessEqual(w_neg, 10.0)
        self.assertTrue(clipped_neg)

    def test_zero_impression_and_missing_logs_do_not_divide_by_zero(self) -> None:
        svc = PilotClickDebiasService()
        logs = (
            PilotClickExposureLog("SKU-TOP1", position=1, impressions=0, clicks=0, logged_propensity=0.0),
        )
        res = svc.debias_approved_parts(_approved_block(), logs)
        self.assertEqual(len(res.candidates), 2)
        self.assertIn("SKU-TOP1", res.zero_impression_skus)
        for cand in res.candidates:
            self.assertTrue(math.isfinite(cand.final_score))
            self.assertEqual(cand.raw_ctr, 0.0)

    def test_empty_approved_parts_returns_empty_candidates_safely(self) -> None:
        empty_block = AirspaceBlockResult(
            query_id="Q-M5-EMPTY",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=2,
            config_digest="digest-v2",
            evaluated_at="2026-06-15T06:30:00Z",
            approved_parts=(),
            blocked_tickets=(),
            input_candidate_count=0,
        )
        res = PilotClickDebiasService().debias_approved_parts(empty_block, ())
        self.assertEqual(res.candidates, ())
        self.assertEqual(res.policy_version, 2)
        self.assertEqual(res.snips_utility_estimate, 0.0)

    def test_position_decay_propensity_monotonically_decreases_with_rank(self) -> None:
        p1 = estimate_position_propensity(1, eta=0.65)
        p2 = estimate_position_propensity(2, eta=0.65)
        p5 = estimate_position_propensity(5, eta=0.65)
        self.assertAlmostEqual(p1, 1.0, places=9)
        self.assertGreater(p1, p2)
        self.assertGreater(p2, p5)

    def test_snips_utility_estimate_and_click_clamping_over_impressions(self) -> None:
        svc = PilotClickDebiasService()
        logs = (
            PilotClickExposureLog("SKU-TOP1", position=1, impressions=10, clicks=999, logged_propensity=0.8),
            PilotClickExposureLog("SKU-LOW4", position=2, impressions=10, clicks=5, logged_propensity=0.5),
        )
        res = svc.debias_approved_parts(_approved_block(), logs)
        # Clicks exceeding impressions must be clamped to impressions so raw_ctr <= 1.0
        by_sku = {c.sku: c for c in res.candidates}
        self.assertAlmostEqual(by_sku["SKU-TOP1"].raw_ctr, 1.0, places=9)
        self.assertGreater(res.snips_utility_estimate, 0.0)
        self.assertLessEqual(res.snips_utility_estimate, 1.0)


if __name__ == "__main__":
    unittest.main()
