"""Unit tests for M7 repair_recall_ledger WAL persistence, conservation, and atomic export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from drone_part_recall.airspace_mod_blocker.contracts import (
    AirspaceBlockResult,
    ApprovedPartCandidate,
    BlockedModTicket,
)
from drone_part_recall.core.drone_wal_db import DroneWalDatabase
from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.pilot_click_debias.contracts import (
    DebiasedPartCandidate,
    DebiasedRecallResult,
)
from drone_part_recall.repair_recall_ledger import RepairRecallLedgerService


def _build_consistent_inputs() -> tuple[FirmwareGateSnapshot, AirspaceBlockResult, DebiasedRecallResult]:
    snap = FirmwareGateSnapshot(
        policy_key="ag-drone-compat-default",
        version=2,
        config_digest="digest-v2-abc",
        airframe_firmware_rules={},
        banned_mod_skus=("MOD-OVL-75L",),
        airspace_ban_rules=(),
    )
    block = AirspaceBlockResult(
        query_id="Q-M7-001",
        airframe_model="T50",
        firmware_version="01.04.0200",
        airspace_zone="HEILONGJIANG-NORTH",
        policy_version=2,
        config_digest="digest-v2-abc",
        evaluated_at="2026-06-15T06:30:00Z",
        approved_parts=(
            ApprovedPartCandidate("OEM-T50-NOZ", "T50喷头", "nozzle", 0.9, 1, ("airframe_bm25",), "ALLOW", "R1"),
        ),
        blocked_tickets=(
            BlockedModTicket("BLK-001", "MOD-OVL-75L", "超载药箱", 2, "BANNED-SKU-V2", "banned_mod_sku", "Banned", "HEILONGJIANG-NORTH", "2026-06-15T06:30:00Z"),
        ),
        input_candidate_count=2,
    )
    debiased = DebiasedRecallResult(
        query_id="Q-M7-001",
        policy_version=2,
        config_digest="digest-v2-abc",
        candidates=(
            DebiasedPartCandidate("OEM-T50-NOZ", "T50喷头", "nozzle", 0.9, 0.2, 0.8, 1.25, 0.2, 0.65, 1, 0, "ALLOW"),
        ),
        snips_utility_estimate=0.2,
    )
    return snap, block, debiased


class TestRepairRecallLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "ledger_test.db"
        self.export_dir = Path(self._tmp.name) / "exports"
        self.db = DroneWalDatabase(self.db_path)
        self.svc = RepairRecallLedgerService(self.db, default_export_dir=self.export_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_persists_audit_and_blocked_tickets_in_wal(self) -> None:
        snap, block, debiased = _build_consistent_inputs()
        record = self.svc.record_pipeline_audit("PILOT-01", block, debiased, snap)
        self.assertTrue(record.conservation.conservation_ok)

        fetched = self.svc.get_audit_record(record.audit_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["query_id"], "Q-M7-001")
        self.assertEqual(len(fetched["blocked_tickets"]), 1)

        tickets = self.svc.list_blocked_tickets(audit_id=record.audit_id)
        self.assertEqual(len(tickets), 1)
        self.assertEqual(tickets[0]["sku"], "MOD-OVL-75L")

    def test_conservation_rejects_missing_candidate_count_mismatch(self) -> None:
        snap, block, debiased = _build_consistent_inputs()
        broken_block = AirspaceBlockResult(
            query_id=block.query_id,
            airframe_model=block.airframe_model,
            firmware_version=block.firmware_version,
            airspace_zone=block.airspace_zone,
            policy_version=block.policy_version,
            config_digest=block.config_digest,
            evaluated_at=block.evaluated_at,
            approved_parts=block.approved_parts,
            blocked_tickets=block.blocked_tickets,
            input_candidate_count=5,
        )
        with self.assertRaises(ValueError):
            self.svc.record_pipeline_audit("PILOT-01", broken_block, debiased, snap, strict_conservation=True)

    def test_conservation_rejects_overlapping_approved_and_blocked_sku(self) -> None:
        snap, block, debiased = _build_consistent_inputs()
        overlap_block = AirspaceBlockResult(
            query_id=block.query_id,
            airframe_model=block.airframe_model,
            firmware_version=block.firmware_version,
            airspace_zone=block.airspace_zone,
            policy_version=block.policy_version,
            config_digest=block.config_digest,
            evaluated_at=block.evaluated_at,
            approved_parts=block.approved_parts,
            blocked_tickets=(
                BlockedModTicket("BLK-DUP", "OEM-T50-NOZ", "冲突件", 2, "R1", "banned_mod_sku", "Dup", "Z", "2026-06-15T06:30:00Z"),
            ),
            input_candidate_count=2,
        )
        with self.assertRaises(ValueError):
            self.svc.record_pipeline_audit("PILOT-01", overlap_block, debiased, snap, strict_conservation=True)

    def test_conservation_rejects_policy_version_drift(self) -> None:
        snap, block, debiased = _build_consistent_inputs()
        stale_debiased = DebiasedRecallResult(
            query_id=debiased.query_id,
            policy_version=1,
            config_digest="digest-v1-stale",
            candidates=debiased.candidates,
        )
        with self.assertRaises(ValueError):
            self.svc.record_pipeline_audit("PILOT-01", block, stale_debiased, snap, strict_conservation=True)

    def test_atomic_json_export_writes_valid_checksummed_file_with_no_temp_leftovers(self) -> None:
        snap, block, debiased = _build_consistent_inputs()
        record = self.svc.record_pipeline_audit("PILOT-02", block, debiased, snap)
        manifest = self.svc.export_audit_json(record)

        out_path = Path(manifest.output_path)
        self.assertTrue(out_path.is_file())
        self.assertGreater(manifest.bytes_written, 50)
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["report_checksum_sha256"], manifest.payload_sha256)
        self.assertEqual(parsed["audit_record"]["audit_id"], record.audit_id)

        leftover_tmp = list(self.export_dir.glob("*.tmp"))
        self.assertEqual(leftover_tmp, [])

    def test_list_recent_audits_returns_latest_records(self) -> None:
        snap, block, debiased = _build_consistent_inputs()
        rec1 = self.svc.record_pipeline_audit("PILOT-A", block, debiased, snap)
        rec2 = self.svc.record_pipeline_audit("PILOT-B", block, debiased, snap)
        recent = self.svc.list_recent_audits(limit=10)
        ids = {row["audit_id"] for row in recent}
        self.assertIn(rec1.audit_id, ids)
        self.assertIn(rec2.audit_id, ids)


if __name__ == "__main__":
    unittest.main()
