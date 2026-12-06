"""Service facade for M5 pilot click IPS position-bias debiasing."""

from __future__ import annotations

from typing import Sequence

from drone_part_recall.airspace_mod_blocker.contracts import AirspaceBlockResult
from drone_part_recall.pilot_click_debias.contracts import (
    DebiasedPartCandidate,
    DebiasedRecallResult,
    IpsDebiasConfig,
    PilotClickExposureLog,
)
from drone_part_recall.part_channel_merger.coverage_ranker import (
    infer_requested_categories,
    plan_category_coverage,
)
from drone_part_recall.pilot_click_debias.ips_estimator import PilotIpsEstimator


class PilotClickDebiasService:
    """Re-ranks compliance-approved drone spare parts by removing top-position click bias."""

    def __init__(self, config: IpsDebiasConfig | None = None) -> None:
        self._config = config or IpsDebiasConfig()
        self._config.validate()
        self._estimator = PilotIpsEstimator(self._config)

    @property
    def config(self) -> IpsDebiasConfig:
        return self._config

    def debias_approved_parts(
        self,
        block_result: AirspaceBlockResult,
        click_logs: Sequence[PilotClickExposureLog],
        query_text: str = "",
        page_size: int | None = None,
        requested_categories: Sequence[str] | None = None,
    ) -> DebiasedRecallResult:
        """Apply IPS debiasing, then a category-coverage aware terminal re-rank.

        The whole approved set is always returned so the candidate count is
        conserved for the M7 audit; candidates past the terminal front page are
        flagged ``is_alternate=True`` and act as ranked alternates (候补).
        """
        per_sku, snips_utility, clipped_count, zero_imp = self._estimator.summarize_click_logs(
            click_logs
        )
        if not block_result.approved_parts:
            return DebiasedRecallResult(
                query_id=block_result.query_id,
                policy_version=block_result.policy_version,
                config_digest=block_result.config_digest,
                candidates=(),
                snips_utility_estimate=snips_utility,
                clipped_propensity_count=clipped_count,
                zero_impression_skus=zero_imp,
                requested_categories=tuple(requested_categories or ()),
            )

        alpha = self._config.debias_blend_alpha
        scored_rows: list[
            tuple[float, int, str, float, float, float, float, int, object]
        ] = []

        for pre_rank, part in enumerate(block_result.approved_parts, start=1):
            metrics = per_sku.get(part.sku)
            if metrics is None:
                raw_ctr, eff_prop, ips_w, ips_rel = 0.0, 1.0, 1.0, 0.0
            else:
                raw_ctr, eff_prop, ips_w, ips_rel = metrics
            final_score = (1.0 - alpha) * part.fused_score + alpha * ips_rel
            scored_rows.append(
                (
                    final_score,
                    pre_rank,
                    part.sku,
                    raw_ctr,
                    eff_prop,
                    ips_w,
                    ips_rel,
                    pre_rank,
                    part,
                )
            )

        scored_rows.sort(key=lambda row: (-round(row[0], 12), row[1], row[2]))

        if requested_categories is None:
            requested = infer_requested_categories(query_text)
        else:
            requested = tuple(dict.fromkeys(str(c) for c in requested_categories if str(c)))
        target_front = page_size if page_size is not None else self._config.terminal_page_size

        plan = plan_category_coverage(
            ordered=[(row[2], row[8].category) for row in scored_rows],
            front_size=target_front,
            requested_categories=requested,
            max_category_share=self._config.max_category_share,
        )

        front_set = set(plan.front_indices)
        ranked: list[DebiasedPartCandidate] = []
        for final_pos, idx in enumerate(
            plan.front_indices + plan.alternate_indices, start=1
        ):
            (
                final_score,
                _tie_pre,
                _sku,
                raw_ctr,
                eff_prop,
                ips_w,
                ips_rel,
                pre_rank,
                part_obj,
            ) = scored_rows[idx]
            ranked.append(
                DebiasedPartCandidate(
                    sku=part_obj.sku,
                    part_name=part_obj.part_name,
                    category=part_obj.category,
                    fused_score=part_obj.fused_score,
                    raw_ctr=raw_ctr,
                    effective_propensity=eff_prop,
                    ips_weight=ips_w,
                    ips_relevance=ips_rel,
                    final_score=final_score,
                    final_rank=final_pos,
                    rank_delta=pre_rank - final_pos,
                    compliance_action=part_obj.compliance_action,
                    warnings=part_obj.warnings,
                    is_alternate=idx not in front_set,
                )
            )

        covered = tuple(entry.category for entry in plan.category_summary)
        displaced = tuple(scored_rows[idx][2] for idx in plan.displaced_indices)
        return DebiasedRecallResult(
            query_id=block_result.query_id,
            policy_version=block_result.policy_version,
            config_digest=block_result.config_digest,
            candidates=tuple(ranked),
            snips_utility_estimate=snips_utility,
            clipped_propensity_count=clipped_count,
            zero_impression_skus=zero_imp,
            requested_categories=requested,
            covered_categories=covered,
            uncovered_categories=plan.uncovered_requested,
            category_coverage=plan.category_summary,
            displaced_alternates=displaced,
        )
