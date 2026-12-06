"""Unit tests for M6 firmware_gate_cache covering  (WAL CAS) and  (digest invalidation)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from drone_part_recall.core.drone_wal_db import DroneWalDatabase
from drone_part_recall.firmware_gate_cache import (
    FirmwareGateCacheService,
    FirmwareGateSnapshot,
    FirmwareGateUpdateRequest,
    FirmwareGateVersionConflictError,
)


def _policy_seed() -> dict:
    return {
        "policy_key": "ag-drone-compat-test",
        "initial_version": 1,
        "airframe_firmware_rules": {
            "T50": {
                "min_firmware": "01.02.0400",
                "max_firmware": "02.08.9999",
                "allowed_bus_voltages_v": [52.0],
            }
        },
        "banned_mod_skus": ["MOD-RNG-9000"],
        "airspace_ban_rules": [],
        "channel_weights": {"airframe_bm25": 0.52, "compat_vector": 0.48},
    }


class TestFirmwareGateCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "gate_test.db"
        self.db = DroneWalDatabase(self.db_path)
        self.svc = FirmwareGateCacheService(self.db, policy_key="ag-drone-compat-test")
        self.initial = self.svc.bootstrap_from_dict(_policy_seed())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_wal_journal_mode_enabled_and_seed_idempotent(self) -> None:
        self.assertEqual(self.db.journal_mode(), "wal")
        second = self.svc.bootstrap_from_dict(_policy_seed())
        self.assertEqual(second.version, 1)
        self.assertEqual(second.config_digest, self.initial.config_digest)

    def test_optimistic_lock_commits_fresh_version_and_rejects_stale_writer(self) -> None:
        """Concurrent writer targeting stale expected_version=1 raises conflict without overwriting v2."""
        v2 = self.svc.update_gate(
            FirmwareGateUpdateRequest(
                policy_key="ag-drone-compat-test",
                expected_version=1,
                updated_by="safety-lead-a",
                change_note="Ban unauthorized 75L tank",
                add_banned_skus=("MOD-OVL-75L",),
            )
        )
        self.assertEqual(v2.version, 2)
        self.assertIn("MOD-OVL-75L", v2.banned_mod_skus)

        with self.assertRaises(FirmwareGateVersionConflictError) as ctx:
            self.svc.update_gate(
                FirmwareGateUpdateRequest(
                    policy_key="ag-drone-compat-test",
                    expected_version=1,
                    updated_by="safety-lead-b",
                    change_note="Stale concurrent write",
                    add_banned_skus=("MOD-STALE-999",),
                )
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)

        active = self.svc.get_active_snapshot(refresh=True)
        self.assertEqual(active.version, 2)
        self.assertNotIn("MOD-STALE-999", active.banned_mod_skus)
        self.assertIn("MOD-OVL-75L", active.banned_mod_skus)

    def test_policy_bump_changes_digest_and_notifies_cache_listeners(self) -> None:
        """Bumping policy updates SHA-256 config_digest and invokes registered invalidation listeners."""
        observed: list[FirmwareGateSnapshot] = []
        self.svc.register_invalidation_listener(observed.append)
        old_digest = self.initial.config_digest
        self.assertTrue(self.svc.is_digest_fresh(1, old_digest))

        v2 = self.svc.update_gate(
            FirmwareGateUpdateRequest(
                policy_key="ag-drone-compat-test",
                expected_version=1,
                updated_by="ops-c",
                change_note="Adjust channel weights",
                channel_weight_overrides={"airframe_bm25": 0.60, "compat_vector": 0.40},
            )
        )
        self.assertNotEqual(v2.config_digest, old_digest)
        self.assertFalse(self.svc.is_digest_fresh(1, old_digest))
        self.assertTrue(self.svc.is_digest_fresh(2, v2.config_digest))
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0].version, 2)

    def test_version_history_records_every_committed_revision(self) -> None:
        self.svc.update_gate(
            FirmwareGateUpdateRequest(
                policy_key="ag-drone-compat-test",
                expected_version=1,
                updated_by="eng-1",
                change_note="v2 add sku",
                add_banned_skus=("MOD-A",),
            )
        )
        self.svc.update_gate(
            FirmwareGateUpdateRequest(
                policy_key="ag-drone-compat-test",
                expected_version=2,
                updated_by="eng-2",
                change_note="v3 remove sku",
                remove_banned_skus=("MOD-A",),
            )
        )
        history = self.svc.list_version_history()
        self.assertEqual([h["version"] for h in history], [1, 2, 3])
        self.assertEqual(len({h["config_digest"] for h in history}), 3)

    def test_firmware_rule_override_persists_across_new_service_instance(self) -> None:
        self.svc.update_gate(
            FirmwareGateUpdateRequest(
                policy_key="ag-drone-compat-test",
                expected_version=1,
                updated_by="fw-team",
                change_note="Raise T50 min firmware",
                firmware_rule_overrides={"T50": {"min_firmware": "01.05.0000"}},
            )
        )
        fresh_svc = FirmwareGateCacheService(self.db, policy_key="ag-drone-compat-test")
        reloaded = fresh_svc.get_active_snapshot(refresh=True)
        self.assertEqual(reloaded.version, 2)
        self.assertEqual(reloaded.airframe_firmware_rules["T50"].min_firmware, "01.05.0000")

    def test_missing_policy_raises_key_error_on_update(self) -> None:
        with self.assertRaises(KeyError):
            self.svc.update_gate(
                FirmwareGateUpdateRequest(
                    policy_key="nonexistent-policy",
                    expected_version=1,
                    updated_by="tester",
                    change_note="invalid key",
                )
            )


if __name__ == "__main__":
    unittest.main()
