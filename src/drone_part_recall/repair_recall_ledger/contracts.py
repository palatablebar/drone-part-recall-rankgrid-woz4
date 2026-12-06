"""Public data contracts for repair recall audit ledger and atomic report export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ConservationCheckReport:
    merged_count: int
    approved_count: int
    blocked_count: int
    debiased_count: int
    disjoint_sku_ok: bool
    policy_alignment_ok: bool
    conservation_ok: bool
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "merged_count": self.merged_count,
            "approved_count": self.approved_count,
            "blocked_count": self.blocked_count,
            "debiased_count": self.debiased_count,
            "disjoint_sku_ok": self.disjoint_sku_ok,
            "policy_alignment_ok": self.policy_alignment_ok,
            "conservation_ok": self.conservation_ok,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class RecallAuditRecord:
    audit_id: str
    query_id: str
    pilot_id: str
    airframe_model: str
    firmware_version: str
    airspace_zone: str
    policy_key: str
    policy_version: int
    config_digest: str
    conservation: ConservationCheckReport
    debiased_parts: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    blocked_tickets: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    recorded_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "query_id": self.query_id,
            "pilot_id": self.pilot_id,
            "airframe_model": self.airframe_model,
            "firmware_version": self.firmware_version,
            "airspace_zone": self.airspace_zone,
            "policy_key": self.policy_key,
            "policy_version": self.policy_version,
            "config_digest": self.config_digest,
            "conservation": self.conservation.to_dict(),
            "debiased_parts": list(self.debiased_parts),
            "blocked_tickets": list(self.blocked_tickets),
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class AuditExportManifest:
    audit_id: str
    output_path: str
    payload_sha256: str
    bytes_written: int
    exported_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "output_path": self.output_path,
            "payload_sha256": self.payload_sha256,
            "bytes_written": self.bytes_written,
            "exported_at": self.exported_at,
        }
