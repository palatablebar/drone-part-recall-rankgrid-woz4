"""Unit tests for M2 compat_embed_fetch Welford standardization and  zero-variance guard."""

from __future__ import annotations

import math
import unittest

from drone_part_recall.compat_embed_fetch import (
    CompatEmbedFetchService,
    CompatEmbedQuery,
    PartCompatProfile,
)
from drone_part_recall.compat_embed_fetch.vector_matcher import (
    WelfordFeatureScaler,
    guarded_cosine_similarity,
    guarded_distance_affinity,
)


def _sample_profiles() -> list[PartCompatProfile]:
    return [
        PartCompatProfile(
            sku="OEM-T50-ESC-120",
            part_name="T50 120A 无刷电调",
            category="esc",
            airframe_models=("T50",),
            specs={
                "rated_voltage_v": 52.0,
                "max_current_a": 120.0,
                "mount_pitch_mm": 32.0,
                "shaft_diameter_mm": 12.0,
                "flow_rate_lpm": 0.0,
                "connector_pins": 6.0,
                "pwm_freq_hz": 400.0,
                "ip_rating_code": 67.0,
            },
        ),
        PartCompatProfile(
            sku="OEM-T50-NOZ-C02",
            part_name="T50 离心喷头",
            category="nozzle",
            airframe_models=("T50", "T40"),
            specs={
                "rated_voltage_v": 52.0,
                "max_current_a": 18.0,
                "mount_pitch_mm": 32.0,
                "shaft_diameter_mm": 10.0,
                "flow_rate_lpm": 8.0,
                "connector_pins": 6.0,
                "pwm_freq_hz": 400.0,
                "ip_rating_code": 67.0,
            },
        ),
        PartCompatProfile(
            sku="OEM-P100-NOZ-48V",
            part_name="P100Pro 48V 喷头",
            category="nozzle",
            airframe_models=("P100Pro",),
            specs={
                "rated_voltage_v": 48.0,
                "max_current_a": 15.0,
                "mount_pitch_mm": 28.0,
                "shaft_diameter_mm": 9.0,
                "flow_rate_lpm": 10.0,
                "connector_pins": 4.0,
                "pwm_freq_hz": 300.0,
                "ip_rating_code": 67.0,
            },
        ),
    ]


class TestCompatEmbedFetch(unittest.TestCase):
    def test_zero_variance_all_identical_specs_no_div_by_zero(self) -> None:
        """Constant feature dimensions across a fleet family mask to 0.0 without ZeroDivisionError."""
        identical = [
            PartCompatProfile(
                sku=f"T50-CONST-{idx}",
                part_name=f"T50 恒压件-{idx}",
                category="esc",
                airframe_models=("T50",),
                specs={
                    "rated_voltage_v": 52.0,
                    "max_current_a": 120.0,
                    "mount_pitch_mm": 32.0,
                    "shaft_diameter_mm": 12.0,
                    "flow_rate_lpm": 0.0,
                    "connector_pins": 6.0,
                    "pwm_freq_hz": 400.0,
                    "ip_rating_code": 67.0,
                },
            )
            for idx in range(4)
        ]
        svc = CompatEmbedFetchService(identical)
        self.assertEqual(len(svc.zero_variance_dims), 8)
        res = svc.search(
            CompatEmbedQuery(
                query_id="Q-M2-ZERO",
                airframe_model="T50",
                target_specs={"rated_voltage_v": 52.0, "max_current_a": 120.0},
                top_k=4,
            )
        )
        self.assertEqual(len(res.hits), 4)
        for hit in res.hits:
            self.assertTrue(math.isfinite(hit.cosine_similarity))
            self.assertTrue(math.isfinite(hit.compat_score))
            self.assertEqual(hit.cosine_similarity, 0.0)

    def test_welford_avoids_catastrophic_cancellation_on_large_offset(self) -> None:
        """Welford variance stays accurate on huge constant offsets where E[x^2]-E[x]^2 collapses."""
        base = 1e9
        values = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        # Naive E[x^2] - E[x]^2 loses precision at 1e9 scale:
        naive_mean = sum(values) / len(values)
        naive_var = sum(v * v for v in values) / len(values) - naive_mean * naive_mean
        self.assertNotAlmostEqual(naive_var, 1.25, places=2)

        scaler = WelfordFeatureScaler(feature_order=("rated_voltage_v",))
        profiles = [
            PartCompatProfile(
                sku=f"SKU-{i}",
                part_name="Probe",
                category="esc",
                airframe_models=("T50",),
                specs={"rated_voltage_v": v},
            )
            for i, v in enumerate(values)
        ]
        stats = scaler.fit(profiles)
        self.assertAlmostEqual(stats[0].variance, 1.25, places=9)
        self.assertFalse(stats[0].zero_variance_masked)

    def test_matching_voltage_and_mechanical_pitch_ranks_highest(self) -> None:
        svc = CompatEmbedFetchService(_sample_profiles())
        res = svc.search(
            CompatEmbedQuery(
                query_id="Q-M2-MATCH",
                airframe_model="T50",
                target_specs={
                    "rated_voltage_v": 52.0,
                    "max_current_a": 120.0,
                    "mount_pitch_mm": 32.0,
                    "shaft_diameter_mm": 12.0,
                    "flow_rate_lpm": 0.0,
                    "connector_pins": 6.0,
                    "pwm_freq_hz": 400.0,
                    "ip_rating_code": 67.0,
                },
                top_k=3,
            )
        )
        self.assertEqual(res.hits[0].sku, "OEM-T50-ESC-120")
        self.assertEqual(res.hits[0].voltage_delta_v, 0.0)
        self.assertGreater(res.hits[0].compat_score, res.hits[-1].compat_score)

    def test_guarded_cosine_and_distance_on_zero_and_empty_vectors(self) -> None:
        self.assertEqual(guarded_cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0)
        self.assertEqual(guarded_cosine_similarity([], []), 0.0)
        self.assertAlmostEqual(guarded_cosine_similarity([3.0, 4.0], [6.0, 8.0]), 1.0, places=9)
        self.assertAlmostEqual(guarded_distance_affinity([1.0, 2.0], [1.0, 2.0]), 1.0, places=9)
        self.assertEqual(guarded_distance_affinity([], []), 0.0)

    def test_non_finite_specs_sanitized_in_inspect_helper(self) -> None:
        svc = CompatEmbedFetchService(_sample_profiles())
        stats, vectors = svc.inspect_welford_standardization(
            [
                {"rated_voltage_v": 52.0, "max_current_a": float("nan")},
                {"rated_voltage_v": 48.0, "max_current_a": float("inf")},
            ]
        )
        self.assertTrue(all(math.isfinite(s.variance) for s in stats))
        for vec in vectors:
            self.assertTrue(all(math.isfinite(x) for x in vec))

    def test_empty_index_returns_safe_empty_result(self) -> None:
        svc = CompatEmbedFetchService(())
        res = svc.search(
            CompatEmbedQuery(
                query_id="Q-M2-EMPTY",
                airframe_model="T50",
                target_specs={"rated_voltage_v": 52.0},
                top_k=5,
            )
        )
        self.assertEqual(res.hits, ())
        self.assertEqual(svc.profile_count, 0)


if __name__ == "__main__":
    unittest.main()
