"""Public data contracts for airspace modification blocking and compliance arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class PartComplianceMeta:
    sku: str
    part_name: str
    category: str
    airframe_models: tuple[str, ...]
    min_firmware: str
    max_firmware: str
    mod_tags: tuple[str, ...] = ()
    rated_voltage_v: float = 52.0
    is_banned_mod: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PartComplianceMeta":
        specs = raw.get("specs") or {}
        return cls(
            sku=str(raw.get("sku", "")).strip(),
            part_name=str(raw.get("part_name", "")).strip(),
            category=str(raw.get("category", "general")).strip(),
            airframe_models=tuple(str(m).strip() for m in (raw.get("airframe_models") or ()) if str(m).strip()),
            min_firmware=str(raw.get("min_firmware", "00.00.0000")).strip(),
            max_firmware=str(raw.get("max_firmware", "99.99.9999")).strip(),
            mod_tags=tuple(str(t).strip() for t in (raw.get("mod_tags") or ()) if str(t).strip()),
            rated_voltage_v=float(specs.get("rated_voltage_v", 52.0) or 52.0),
            is_banned_mod=bool(raw.get("is_banned_mod", False)),
        )


@dataclass(frozen=True)
class AirspaceBlockDecision:
    action: str
    winning_rule_id: str
    winning_priority: int
    reason: str
    matched_rule_ids: tuple[str, ...] = ()
    expired_rule_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "winning_rule_id": self.winning_rule_id,
            "winning_priority": self.winning_priority,
            "reason": self.reason,
            "matched_rule_ids": list(self.matched_rule_ids),
            "expired_rule_ids": list(self.expired_rule_ids),
        }


@dataclass(frozen=True)
class ApprovedPartCandidate:
    sku: str
    part_name: str
    category: str
    fused_score: float
    fused_rank: int
    source_channels: tuple[str, ...]
    compliance_action: str
    matched_rule_id: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "part_name": self.part_name,
            "category": self.category,
            "fused_score": round(self.fused_score, 8),
            "fused_rank": self.fused_rank,
            "source_channels": list(self.source_channels),
            "compliance_action": self.compliance_action,
            "matched_rule_id": self.matched_rule_id,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class BlockedModTicket:
    ticket_id: str
    sku: str
    part_name: str
    policy_version: int
    rule_id: str
    block_category: str
    reason: str
    airspace_zone: str
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "sku": self.sku,
            "part_name": self.part_name,
            "policy_version": self.policy_version,
            "rule_id": self.rule_id,
            "block_category": self.block_category,
            "reason": self.reason,
            "airspace_zone": self.airspace_zone,
            "evaluated_at": self.evaluated_at,
        }


@dataclass(frozen=True)
class AirspaceBlockResult:
    query_id: str
    airframe_model: str
    firmware_version: str
    airspace_zone: str
    policy_version: int
    config_digest: str
    evaluated_at: str
    approved_parts: tuple[ApprovedPartCandidate, ...] = field(default_factory=tuple)
    blocked_tickets: tuple[BlockedModTicket, ...] = field(default_factory=tuple)
    input_candidate_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "airframe_model": self.airframe_model,
            "firmware_version": self.firmware_version,
            "airspace_zone": self.airspace_zone,
            "policy_version": self.policy_version,
            "config_digest": self.config_digest,
            "evaluated_at": self.evaluated_at,
            "input_candidate_count": self.input_candidate_count,
            "approved_parts": [p.to_dict() for p in self.approved_parts],
            "blocked_tickets": [t.to_dict() for t in self.blocked_tickets],
        }
