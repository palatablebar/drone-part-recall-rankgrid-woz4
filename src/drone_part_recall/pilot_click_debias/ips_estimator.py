"""Clipped Inverse Propensity Scoring (IPS) and SNIPS position-bias estimator."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Sequence

from drone_part_recall.pilot_click_debias.contracts import (
    IpsDebiasConfig,
    PilotClickExposureLog,
)


def estimate_position_propensity(position: int, eta: float) -> float:
    """Compute examination probability (1 / rank)^eta under cascade position bias."""
    safe_pos = max(1, int(position))
    return float(safe_pos) ** (-float(eta))


def resolve_clipped_propensity(
    log: PilotClickExposureLog,
    config: IpsDebiasConfig,
) -> tuple[float, float, bool]:
    """Resolve propensity with lower-bound clipping and max IPS weight cap."""
    raw_prop = log.logged_propensity
    used_fallback = False
    if raw_prop is None or not math.isfinite(raw_prop) or raw_prop <= 0.0:
        raw_prop = estimate_position_propensity(log.position, config.position_decay_eta)
        used_fallback = True

    was_clipped = used_fallback or (raw_prop < config.min_propensity) or (raw_prop > 1.0)
    bounded_prop = max(config.min_propensity, min(1.0, raw_prop))
    ips_weight = min(1.0 / bounded_prop, config.max_ips_weight)
    if (1.0 / bounded_prop) > config.max_ips_weight:
        was_clipped = True
    return bounded_prop, ips_weight, was_clipped


class PilotIpsEstimator:
    """Estimates unbiased spare-part click relevance via Horvitz-Thompson IPS and SNIPS."""

    def __init__(self, config: IpsDebiasConfig | None = None) -> None:
        self._config = config or IpsDebiasConfig()
        self._config.validate()

    @property
    def config(self) -> IpsDebiasConfig:
        return self._config

    def summarize_click_logs(
        self,
        logs: Sequence[PilotClickExposureLog],
    ) -> tuple[dict[str, tuple[float, float, float, float]], float, int, tuple[str, ...]]:
        """Aggregate per-SKU raw CTR, clipped propensity, IPS weight, and IPS relevance.

        Returns:
            (per_sku_metrics, snips_utility, clipped_count, zero_impression_skus)
            where per_sku_metrics[sku] = (raw_ctr, avg_propensity, avg_ips_weight, ips_relevance)
        """
        grouped: dict[str, list[PilotClickExposureLog]] = defaultdict(list)
        for item in logs:
            if item.sku:
                grouped[item.sku].append(item)

        per_sku: dict[str, tuple[float, float, float, float]] = {}
        zero_imp_skus: list[str] = []
        clipped_count = 0
        snips_num = 0.0
        snips_den = 0.0

        for sku in sorted(grouped.keys()):
            sku_logs = grouped[sku]
            total_impressions = 0
            total_clicks = 0
            weighted_clicks = 0.0
            weighted_impressions = 0.0
            prop_sum = 0.0
            weight_sum = 0.0

            for entry in sku_logs:
                prop, ips_w, clipped = resolve_clipped_propensity(entry, self._config)
                if clipped:
                    clipped_count += 1
                safe_clicks = min(entry.clicks, entry.impressions) if entry.impressions > 0 else 0
                total_impressions += entry.impressions
                total_clicks += safe_clicks
                weighted_clicks += float(safe_clicks) * ips_w
                weighted_impressions += float(entry.impressions) * ips_w
                prop_sum += prop
                weight_sum += ips_w

            avg_prop = prop_sum / float(len(sku_logs))
            avg_weight = weight_sum / float(len(sku_logs))

            if total_impressions <= 0:
                zero_imp_skus.append(sku)
                per_sku[sku] = (0.0, avg_prop, avg_weight, 0.0)
                continue

            raw_ctr = float(total_clicks) / float(total_impressions)
            # Horvitz-Thompson IPS estimator: E[Click / Propensity] per impression
            raw_ips_rel = weighted_clicks / float(total_impressions)
            # Smooth bounded projection into [0, 1) preserving strict monotonicity
            bounded_ips_rel = raw_ips_rel / (1.0 + raw_ips_rel) if raw_ips_rel > 0.0 else 0.0
            per_sku[sku] = (raw_ctr, avg_prop, avg_weight, bounded_ips_rel)
            snips_num += weighted_clicks
            snips_den += weighted_impressions

        snips_utility = (snips_num / snips_den) if snips_den > 0.0 else 0.0
        return per_sku, snips_utility, clipped_count, tuple(zero_imp_skus)
