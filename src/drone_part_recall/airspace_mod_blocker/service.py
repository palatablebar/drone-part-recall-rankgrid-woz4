"""Service facade for M4 airspace compliance filtering and blocked-mod ticket generation."""

from __future__ import annotations

from datetime import datetime
import hashlib
from typing import Mapping

from drone_part_recall.airspace_mod_blocker.ban_rule_engine import (
    arbitrate_airspace_rules,
    check_firmware_and_airframe_compat,
)
from drone_part_recall.airspace_mod_blocker.contracts import (
    AirspaceBlockDecision,
    AirspaceBlockResult,
    ApprovedPartCandidate,
    BlockedModTicket,
    PartComplianceMeta,
)
from drone_part_recall.core.drone_wal_db import ensure_utc_datetime
from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.part_channel_merger.contracts import MergedRecallResult


class AirspaceModBlockerService:
    """Enforces banned-mod lists, firmware gates, and airspace priority rules on merged candidates."""

    def evaluate_single_part(
        self,
        part_meta: PartComplianceMeta,
        airframe_model: str,
        airspace_zone: str,
        policy_snapshot: FirmwareGateSnapshot,
        query_time: datetime | str,
    ) -> AirspaceBlockDecision:
        """Direct helper to arbitrate airspace rules for one spare part."""
        return arbitrate_airspace_rules(
            rules=policy_snapshot.airspace_ban_rules,
            airframe_model=airframe_model,
            airspace_zone=airspace_zone,
            mod_tags=part_meta.mod_tags,
            query_time=query_time,
        )

    def filter_merged_candidates(
        self,
        merged: MergedRecallResult,
        catalog_meta: Mapping[str, PartComplianceMeta],
        airframe_model: str,
        firmware_version: str,
        airspace_zone: str,
        policy_snapshot: FirmwareGateSnapshot,
        query_time: datetime | str,
    ) -> AirspaceBlockResult:
        """Partition merged recall candidates into approved spare parts and blocked mod tickets."""
        eval_utc = ensure_utc_datetime(query_time)
        eval_iso = eval_utc.isoformat().replace("+00:00", "Z")
        banned_skus = set(policy_snapshot.banned_mod_skus)
        policy_fw_rule = policy_snapshot.airframe_firmware_rules.get(airframe_model)

        approved: list[ApprovedPartCandidate] = []
        tickets: list[BlockedModTicket] = []

        for cand in merged.candidates:
            meta = catalog_meta.get(cand.sku)
            if meta is None:
                tickets.append(
                    self._build_ticket(
                        query_id=merged.query_id,
                        sku=cand.sku,
                        part_name=cand.part_name,
                        policy_version=policy_snapshot.version,
                        rule_id="META-MISSING",
                        block_category="missing_compliance_metadata",
                        reason="Part compliance metadata missing; fail-closed block applied",
                        airspace_zone=airspace_zone,
                        evaluated_at=eval_iso,
                    )
                )
                continue

            if cand.sku in banned_skus or meta.is_banned_mod:
                tickets.append(
                    self._build_ticket(
                        query_id=merged.query_id,
                        sku=cand.sku,
                        part_name=cand.part_name,
                        policy_version=policy_snapshot.version,
                        rule_id=f"BANNED-SKU-V{policy_snapshot.version}",
                        block_category="banned_mod_sku",
                        reason=f"SKU {cand.sku} is blocked by policy v{policy_snapshot.version} banned modification list",
                        airspace_zone=airspace_zone,
                        evaluated_at=eval_iso,
                    )
                )
                continue

            fw_ok, fw_cat, fw_reason = check_firmware_and_airframe_compat(
                part_meta=meta,
                airframe_model=airframe_model,
                firmware_version=firmware_version,
                policy_fw_rule=policy_fw_rule,
            )
            if not fw_ok:
                tickets.append(
                    self._build_ticket(
                        query_id=merged.query_id,
                        sku=cand.sku,
                        part_name=cand.part_name,
                        policy_version=policy_snapshot.version,
                        rule_id=f"FW-GATE-V{policy_snapshot.version}",
                        block_category=fw_cat,
                        reason=fw_reason,
                        airspace_zone=airspace_zone,
                        evaluated_at=eval_iso,
                    )
                )
                continue

            decision = arbitrate_airspace_rules(
                rules=policy_snapshot.airspace_ban_rules,
                airframe_model=airframe_model,
                airspace_zone=airspace_zone,
                mod_tags=meta.mod_tags,
                query_time=eval_utc,
            )
            if decision.action == "DENY":
                tickets.append(
                    self._build_ticket(
                        query_id=merged.query_id,
                        sku=cand.sku,
                        part_name=cand.part_name,
                        policy_version=policy_snapshot.version,
                        rule_id=decision.winning_rule_id,
                        block_category="airspace_rule_deny",
                        reason=decision.reason,
                        airspace_zone=airspace_zone,
                        evaluated_at=eval_iso,
                    )
                )
                continue

            warnings = (decision.reason,) if decision.action == "WARN" else ()
            approved.append(
                ApprovedPartCandidate(
                    sku=cand.sku,
                    part_name=cand.part_name,
                    category=cand.category,
                    fused_score=cand.fused_score,
                    fused_rank=cand.fused_rank,
                    source_channels=cand.source_channels,
                    compliance_action=decision.action,
                    matched_rule_id=decision.winning_rule_id,
                    warnings=warnings,
                )
            )

        return AirspaceBlockResult(
            query_id=merged.query_id,
            airframe_model=airframe_model,
            firmware_version=firmware_version,
            airspace_zone=airspace_zone,
            policy_version=policy_snapshot.version,
            config_digest=policy_snapshot.config_digest,
            evaluated_at=eval_iso,
            approved_parts=tuple(approved),
            blocked_tickets=tuple(tickets),
            input_candidate_count=len(merged.candidates),
        )

    @staticmethod
    def _build_ticket(
        query_id: str,
        sku: str,
        part_name: str,
        policy_version: int,
        rule_id: str,
        block_category: str,
        reason: str,
        airspace_zone: str,
        evaluated_at: str,
    ) -> BlockedModTicket:
        raw_key = f"{query_id}|{sku}|{policy_version}|{rule_id}|{evaluated_at}"
        short_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12].upper()
        return BlockedModTicket(
            ticket_id=f"BLK-{short_hash}",
            sku=sku,
            part_name=part_name,
            policy_version=policy_version,
            rule_id=rule_id,
            block_category=block_category,
            reason=reason,
            airspace_zone=airspace_zone,
            evaluated_at=evaluated_at,
        )
