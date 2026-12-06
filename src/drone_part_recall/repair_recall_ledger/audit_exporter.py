"""Conservation verifier, WAL ledger writer, and atomic JSON audit exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from drone_part_recall.airspace_mod_blocker.contracts import AirspaceBlockResult
from drone_part_recall.core.drone_wal_db import (
    DroneWalDatabase,
    canonical_sha256,
    utc_now_iso,
    write_json_atomic,
)
from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.pilot_click_debias.contracts import DebiasedRecallResult
from drone_part_recall.repair_recall_ledger.contracts import (
    AuditExportManifest,
    ConservationCheckReport,
    RecallAuditRecord,
)


def verify_recall_conservation(
    block_result: AirspaceBlockResult,
    debiased_result: DebiasedRecallResult,
    policy_snapshot: FirmwareGateSnapshot,
) -> ConservationCheckReport:
    """Verify candidate count conservation, SKU disjointness, and policy digest alignment."""
    merged_count = block_result.input_candidate_count
    approved_count = len(block_result.approved_parts)
    blocked_count = len(block_result.blocked_tickets)
    debiased_count = len(debiased_result.candidates)

    violations: list[str] = []
    if merged_count != (approved_count + blocked_count):
        violations.append(
            f"Candidate count mismatch: merged={merged_count} != approved({approved_count}) + blocked({blocked_count})"
        )
    if approved_count != debiased_count:
        violations.append(
            f"Debias count mismatch: approved={approved_count} != debiased={debiased_count}"
        )

    approved_skus = {p.sku for p in block_result.approved_parts}
    blocked_skus = {t.sku for t in block_result.blocked_tickets}
    debiased_skus = {c.sku for c in debiased_result.candidates}

    disjoint_ok = approved_skus.isdisjoint(blocked_skus)
    if not disjoint_ok:
        overlap = sorted(approved_skus & blocked_skus)
        violations.append(f"Overlapping SKUs in approved and blocked sets: {overlap}")
    if approved_skus != debiased_skus:
        violations.append("Debiased SKU set diverges from approved SKU set")

    policy_alignment_ok = (
        block_result.policy_version == policy_snapshot.version
        and debiased_result.policy_version == policy_snapshot.version
        and block_result.config_digest == policy_snapshot.config_digest
        and debiased_result.config_digest == policy_snapshot.config_digest
    )
    if not policy_alignment_ok:
        violations.append(
            f"Policy version/digest drift detected (snapshot v{policy_snapshot.version}, "
            f"block v{block_result.policy_version}, debias v{debiased_result.policy_version})"
        )

    return ConservationCheckReport(
        merged_count=merged_count,
        approved_count=approved_count,
        blocked_count=blocked_count,
        debiased_count=debiased_count,
        disjoint_sku_ok=disjoint_ok,
        policy_alignment_ok=policy_alignment_ok,
        conservation_ok=not violations,
        violations=tuple(violations),
    )


class RecallAuditRepository:
    """Persists audit ledger rows and blocked modification tickets inside SQLite WAL."""

    def __init__(self, database: DroneWalDatabase) -> None:
        self._db = database

    def persist_record(self, record: RecallAuditRecord) -> None:
        payload_json = json.dumps(record.to_dict(), sort_keys=True, ensure_ascii=False)
        with self._db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO recall_audit_ledger (
                    audit_id, query_id, pilot_id, airframe_model, firmware_version,
                    airspace_zone, policy_key, policy_version, config_digest,
                    merged_count, approved_count, blocked_count, debiased_count,
                    conservation_ok, payload_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    record.query_id,
                    record.pilot_id,
                    record.airframe_model,
                    record.firmware_version,
                    record.airspace_zone,
                    record.policy_key,
                    record.policy_version,
                    record.config_digest,
                    record.conservation.merged_count,
                    record.conservation.approved_count,
                    record.conservation.blocked_count,
                    record.conservation.debiased_count,
                    1 if record.conservation.conservation_ok else 0,
                    payload_json,
                    record.recorded_at,
                ),
            )
            for ticket in record.blocked_tickets:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO blocked_mod_tickets (
                        ticket_id, audit_id, sku, part_name, policy_version,
                        rule_id, block_category, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(ticket["ticket_id"]),
                        record.audit_id,
                        str(ticket["sku"]),
                        str(ticket["part_name"]),
                        int(ticket["policy_version"]),
                        str(ticket["rule_id"]),
                        str(ticket["block_category"]),
                        str(ticket["reason"]),
                        record.recorded_at,
                    ),
                )

    def fetch_by_audit_id(self, audit_id: str) -> dict[str, Any] | None:
        with self._db.read_connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM recall_audit_ledger WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
            return None if row is None else json.loads(str(row["payload_json"]))

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, query_id, pilot_id, airframe_model, firmware_version,
                       airspace_zone, policy_version, merged_count, approved_count,
                       blocked_count, debiased_count, conservation_ok, recorded_at
                FROM recall_audit_ledger
                ORDER BY recorded_at DESC, audit_id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_blocked_tickets(self, audit_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        with self._db.read_connection() as conn:
            if audit_id:
                rows = conn.execute(
                    """
                    SELECT ticket_id, audit_id, sku, part_name, policy_version,
                           rule_id, block_category, reason, created_at
                    FROM blocked_mod_tickets
                    WHERE audit_id = ?
                    ORDER BY sku ASC
                    LIMIT ?
                    """,
                    (audit_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ticket_id, audit_id, sku, part_name, policy_version,
                           rule_id, block_category, reason, created_at
                    FROM blocked_mod_tickets
                    ORDER BY created_at DESC, ticket_id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def export_record_atomic(
        self,
        record: RecallAuditRecord,
        export_dir: str | Path,
    ) -> AuditExportManifest:
        out_dir = Path(export_dir)
        out_path = out_dir / f"{record.audit_id}.json"
        payload = record.to_dict()
        digest = canonical_sha256(payload)
        envelope = {
            "report_checksum_sha256": digest,
            "audit_record": payload,
        }
        written_path = write_json_atomic(out_path, envelope)
        size = written_path.stat().st_size
        return AuditExportManifest(
            audit_id=record.audit_id,
            output_path=str(written_path),
            payload_sha256=digest,
            bytes_written=size,
            exported_at=utc_now_iso(),
        )
