"""Scale-invariant empirical quantile and RRF calibration engine with empty-set protection."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from drone_part_recall.part_channel_merger.contracts import (
    ChannelCandidate,
    MergedPartCandidate,
    MergerConfig,
)
from drone_part_recall.part_channel_merger.coverage_ranker import plan_category_coverage


def calibrate_channel_scores(
    candidates: Sequence[ChannelCandidate],
    rrf_k: int = 60,
) -> dict[str, tuple[float, float, float]]:
    """Map raw channel scores to tie-aware empirical quantiles and RRF values.

    Any strictly increasing affine transform ``s' = alpha * s + beta`` (``alpha > 0``)
    preserves exact relative order and ties, yielding identical quantile and RRF scores.
    """
    valid: list[ChannelCandidate] = [
        item for item in candidates if item.sku and math.isfinite(item.raw_score)
    ]
    if not valid:
        return {}

    dedup: dict[str, ChannelCandidate] = {}
    for item in valid:
        prev = dedup.get(item.sku)
        if prev is None or item.raw_score > prev.raw_score:
            dedup[item.sku] = item

    ordered = sorted(dedup.values(), key=lambda c: (-c.raw_score, c.sku))
    n = len(ordered)
    max_rrf = 1.0 / float(rrf_k + 1)
    calibrated: dict[str, tuple[float, float, float]] = {}

    idx = 0
    while idx < n:
        end = idx
        anchor_score = ordered[idx].raw_score
        while end + 1 < n and math.isclose(
            ordered[end + 1].raw_score,
            anchor_score,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            end += 1
        mid_zero_based = 0.5 * float(idx + end)
        quantile_score = (float(n) - mid_zero_based) / float(n)
        rrf_raw = 1.0 / (float(rrf_k) + mid_zero_based + 1.0)
        rrf_norm = rrf_raw / max_rrf if max_rrf > 0.0 else 0.0
        for pos in range(idx, end + 1):
            cand = ordered[pos]
            calibrated[cand.sku] = (cand.raw_score, quantile_score, rrf_norm)
        idx = end + 1

    return calibrated


def fuse_calibrated_channels(
    channels: Mapping[str, Sequence[ChannelCandidate]],
    config: MergerConfig,
    channel_weights: Mapping[str, float] | None = None,
    top_k: int = 10,
    channel_reliability: Mapping[str, float] | None = None,
    requested_categories: Sequence[str] = (),
) -> tuple[list[MergedPartCandidate], tuple[str, ...], tuple[str, ...], str, dict[str, float]]:
    """Fuse arbitrary heterogeneous recall channels with scale invariance and empty guards.

    ``channel_reliability`` down-weights channels whose evidence is degenerate
    (e.g. an all-zero-variance compatibility vector) so they cannot squeeze out a
    more trustworthy lexical channel at full weight. Reliability never zeroes a
    channel; it only scales its fusion weight.

    When ``config.enable_category_coverage`` is set, the top-``k`` cut is chosen
    coverage-aware: one category may not fill the whole page, and every
    ``requested_categories`` entry gets a slot when a candidate exists.
    """
    config.validate()
    if top_k <= 0 or not channels:
        empty_names = tuple(sorted(channels.keys())) if channels else ()
        return [], (), empty_names, "empty_recall", {}

    reliability_map = dict(config.default_channel_reliability)
    if channel_reliability:
        for ch_name, r_val in channel_reliability.items():
            parsed = float(r_val)
            if math.isfinite(parsed) and parsed > 0.0:
                reliability_map[ch_name] = parsed

    weights_map = dict(config.default_channel_weights)
    if channel_weights:
        for ch_name, w_val in channel_weights.items():
            if math.isfinite(float(w_val)) and float(w_val) > 0.0:
                weights_map[ch_name] = float(w_val)

    calibrated_by_channel: dict[str, dict[str, tuple[float, float, float]]] = {}
    meta_by_sku: dict[str, tuple[str, str]] = {}
    active_channels: list[str] = []
    empty_channels: list[str] = []

    for ch_name in sorted(channels.keys()):
        ch_items = channels[ch_name]
        cal = calibrate_channel_scores(ch_items, rrf_k=config.rrf_k)
        if not cal:
            empty_channels.append(ch_name)
            continue
        active_channels.append(ch_name)
        calibrated_by_channel[ch_name] = cal
        for item in ch_items:
            if item.sku and item.sku not in meta_by_sku:
                meta_by_sku[item.sku] = (item.part_name, item.category)

    if not active_channels or not meta_by_sku:
        return [], (), tuple(empty_channels), "empty_recall", {}

    effective_weights = {
        ch: weights_map.get(ch, 1.0) * reliability_map.get(ch, 1.0) for ch in active_channels
    }
    total_ch_weight = math.fsum(effective_weights.values())
    if total_ch_weight <= 0.0:
        effective_weights = {ch: 1.0 for ch in active_channels}
        total_ch_weight = float(len(active_channels))

    q_weight = config.quantile_weight / (config.quantile_weight + config.rrf_weight)
    r_weight = config.rrf_weight / (config.quantile_weight + config.rrf_weight)

    merged_rows: list[tuple[float, str, dict[str, float], dict[str, float], dict[str, float], tuple[str, ...]]] = []
    for sku in sorted(meta_by_sku.keys()):
        raw_map: dict[str, float] = {}
        q_map: dict[str, float] = {}
        rrf_map: dict[str, float] = {}
        sources: list[str] = []
        fused = 0.0
        for ch_name in active_channels:
            entry = calibrated_by_channel[ch_name].get(sku)
            if entry is None:
                continue
            raw_s, q_s, rrf_s = entry
            raw_map[ch_name] = raw_s
            q_map[ch_name] = q_s
            rrf_map[ch_name] = rrf_s
            sources.append(ch_name)
            norm_w = effective_weights[ch_name] / total_ch_weight
            fused += norm_w * (q_weight * q_s + r_weight * rrf_s)
        merged_rows.append((fused, sku, raw_map, q_map, rrf_map, tuple(sources)))

    merged_rows.sort(key=lambda row: (-round(row[0], 12), row[1]))

    if config.enable_category_coverage and len(merged_rows) > top_k:
        plan = plan_category_coverage(
            ordered=[(row[1], meta_by_sku[row[1]][1]) for row in merged_rows],
            front_size=top_k,
            requested_categories=requested_categories,
            max_category_share=config.max_category_share,
        )
        selected_rows = [merged_rows[idx] for idx in plan.front_indices]
        # Keep the returned page in strict fused-score order for downstream readouts.
        selected_rows.sort(key=lambda row: (-round(row[0], 12), row[1]))
    else:
        selected_rows = merged_rows[:top_k]

    degraded_mode = "normal" if not empty_channels else "single_channel_fallback"
    result: list[MergedPartCandidate] = []
    for rank_idx, (fused, sku, raw_map, q_map, rrf_map, sources) in enumerate(
        selected_rows,
        start=1,
    ):
        part_name, category = meta_by_sku[sku]
        result.append(
            MergedPartCandidate(
                sku=sku,
                part_name=part_name,
                category=category,
                fused_score=fused,
                fused_rank=rank_idx,
                channel_raw_scores=raw_map,
                channel_quantiles=q_map,
                channel_rrf_scores=rrf_map,
                source_channels=sources,
            )
        )
    used_reliability = {
        ch: round(reliability_map.get(ch, 1.0), 6) for ch in active_channels
    }
    return result, tuple(active_channels), tuple(empty_channels), degraded_mode, used_reliability
