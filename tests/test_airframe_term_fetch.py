"""Unit tests for M1 airframe_term_fetch BM25 recall and  numerical stability."""

from __future__ import annotations

import math
import unittest

from drone_part_recall.airframe_term_fetch import (
    AirframePartDocument,
    AirframeTermFetchService,
    AirframeTermQuery,
    Bm25HyperParams,
)
from drone_part_recall.airframe_term_fetch.bm25_scorer import (
    stable_logsumexp_softmax,
    stable_sigmoid,
    tokenize_drone_text,
)


def _sample_docs() -> list[AirframePartDocument]:
    return [
        AirframePartDocument(
            sku="OEM-T50-NOZ-01",
            part_name="T50 双雾化离心喷头",
            category="nozzle",
            airframe_models=("T50", "T40"),
            description="T50 52V 离心喷头 防药液腐蚀 维修替换件",
        ),
        AirframePartDocument(
            sku="OEM-T50-ESC-120",
            part_name="T50 120A 无刷电调",
            category="esc",
            airframe_models=("T50",),
            description="T50 52V 无刷电调 400Hz 适配折叠桨叶",
        ),
        AirframePartDocument(
            sku="OEM-P100-NOZ-48",
            part_name="P100Pro 48V 离心喷头",
            category="nozzle",
            airframe_models=("P100Pro",),
            description="P100Pro 专用48V 离心喷头",
        ),
    ]


class TestAirframeTermFetch(unittest.TestCase):
    def test_bm25_ranks_exact_airframe_and_part_terms_first(self) -> None:
        svc = AirframeTermFetchService(_sample_docs())
        res = svc.search(
            AirframeTermQuery(
                query_id="Q-M1-01",
                query_text="T50 离心喷头 52V",
                airframe_model="T50",
                top_k=5,
            )
        )
        self.assertGreaterEqual(len(res.hits), 2)
        self.assertEqual(res.hits[0].sku, "OEM-T50-NOZ-01")
        self.assertTrue(res.hits[0].airframe_matched)
        self.assertAlmostEqual(res.probability_sum, 1.0, places=6)

    def test_extreme_positive_and_negative_scores_no_overflow_or_nan(self) -> None:
        """Shift-stabilized log-sum-exp softmax avoids naive exp() OverflowError and 0/0 NaN."""
        extreme_pos = [5000.0, 4999.0, 4998.0]
        with self.assertRaises(OverflowError):
            _ = [math.exp(x) for x in extreme_pos]

        probs_pos = stable_logsumexp_softmax(extreme_pos, temperature=1.0)
        self.assertEqual(len(probs_pos), 3)
        self.assertTrue(all(math.isfinite(p) for p in probs_pos))
        self.assertAlmostEqual(math.fsum(probs_pos), 1.0, places=9)
        self.assertGreater(probs_pos[0], probs_pos[1])
        self.assertGreater(probs_pos[1], probs_pos[2])

        extreme_neg = [-5000.0, -5001.0, -5005.0]
        probs_neg = stable_logsumexp_softmax(extreme_neg, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs_neg))
        self.assertAlmostEqual(math.fsum(probs_neg), 1.0, places=9)
        self.assertGreater(probs_neg[0], probs_neg[1])

    def test_nan_and_inf_manual_boost_sanitized_in_search(self) -> None:
        """Non-finite manual boosts (NaN/+Inf/-Inf) are clamped cleanly without corrupting ranking."""
        docs = [
            AirframePartDocument(
                sku="EXT-INF-POS",
                part_name="T50 极值电调",
                category="esc",
                airframe_models=("T50",),
                description="T50 电调",
                manual_boost=float("inf"),
            ),
            AirframePartDocument(
                sku="EXT-NAN",
                part_name="T50 空值电调",
                category="esc",
                airframe_models=("T50",),
                description="T50 电调",
                manual_boost=float("nan"),
            ),
            AirframePartDocument(
                sku="EXT-INF-NEG",
                part_name="T50 负无穷电调",
                category="esc",
                airframe_models=("T50",),
                description="T50 电调",
                manual_boost=float("-inf"),
            ),
        ]
        svc = AirframeTermFetchService(docs, Bm25HyperParams(max_score_cap=5000.0))
        res = svc.search(AirframeTermQuery(query_id="Q-M1-INF", query_text="T50 电调", airframe_model="T50", top_k=5))
        self.assertEqual(res.sanitized_extreme_count, 3)
        self.assertEqual(len(res.hits), 3)
        for hit in res.hits:
            self.assertTrue(math.isfinite(hit.raw_bm25))
            self.assertTrue(math.isfinite(hit.stable_prob))
            self.assertTrue(math.isfinite(hit.stable_sigmoid))
        self.assertAlmostEqual(res.probability_sum, 1.0, places=6)

    def test_stable_sigmoid_handles_large_magnitudes(self) -> None:
        self.assertEqual(stable_sigmoid(2000.0), 1.0)
        self.assertEqual(stable_sigmoid(-2000.0), 0.0)
        self.assertAlmostEqual(stable_sigmoid(0.0), 0.5, places=9)
        self.assertAlmostEqual(stable_sigmoid(float("nan")), 0.5, places=9)

    def test_empty_query_and_zero_topk_return_empty_result(self) -> None:
        svc = AirframeTermFetchService(_sample_docs())
        res_empty = svc.search(AirframeTermQuery(query_id="Q-EMPTY", query_text="   ", airframe_model="T50", top_k=5))
        self.assertEqual(res_empty.hits, ())
        self.assertEqual(res_empty.probability_sum, 0.0)

        res_zero = svc.search(AirframeTermQuery(query_id="Q-ZERO", query_text="T50", airframe_model="T50", top_k=0))
        self.assertEqual(res_zero.hits, ())

    def test_mixed_cjk_and_model_tokenizer_and_external_normalization(self) -> None:
        tokens = tokenize_drone_text("T50-ESC 52V 无刷电调")
        self.assertIn("t50-esc", tokens)
        self.assertIn("t50", tokens)
        self.assertIn("52v", tokens)
        self.assertIn("电调", tokens)

        svc = AirframeTermFetchService(_sample_docs())
        probs, changed = svc.normalize_external_scores([1e9, 2500.0, float("nan")])
        self.assertEqual(changed, 2)
        self.assertAlmostEqual(math.fsum(probs), 1.0, places=8)


if __name__ == "__main__":
    unittest.main()
