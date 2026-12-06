"""Unit tests for M4 airspace_mod_blocker covering  and ."""

from __future__ import annotations

import unittest

from drone_part_recall.airspace_mod_blocker import (
    AirspaceModBlockerService,
    PartComplianceMeta,
)
from drone_part_recall.airspace_mod_blocker.ban_rule_engine import (
    arbitrate_airspace_rules,
    is_rule_active_at,
)
from drone_part_recall.firmware_gate_cache.contracts import (
    AirframeFirmwareRule,
    AirspaceRuleRecord,
    FirmwareGateSnapshot,
)
from drone_part_recall.part_channel_merger.contracts import (
    MergedPartCandidate,
    MergedRecallResult,
)


def _build_rules() -> tuple[AirspaceRuleRecord, ...]:
    return (
        AirspaceRuleRecord(
            rule_id="RULE-PROV-ALLOW-90",
            priority=90,
            action="ALLOW",
            airspace_zone="HEILONGJIANG-NORTH",
            airframe_models=("T50",),
            mod_tags=("overload_tank",),
            effective_from="2026-04-01T00:00:00+08:00",
            effective_until="2026-10-01T00:00:00+08:00",
            reason="Provincial trial allow",
        ),
        AirspaceRuleRecord(
            rule_id="RULE-CAAC-DENY-90",
            priority=90,
            action="DENY",
            airspace_zone="*",
            airframe_models=("T50", "T40"),
            mod_tags=("overload_tank",),
            effective_from="2026-01-01T00:00:00+08:00",
            effective_until="2027-01-01T00:00:00+08:00",
            reason="National overload ban",
        ),
        AirspaceRuleRecord(
            rule_id="RULE-TEMP-RF-75",
            priority=75,
            action="DENY",
            airspace_zone="AIRPORT-BUFFER-5KM",
            airframe_models=("*",),
            mod_tags=("high_power_rf",),
            effective_from="2026-05-01T00:00:00Z",
            effective_until="2026-11-01T00:00:00Z",
            reason="Airport buffer RF restriction",
        ),
        AirspaceRuleRecord(
            rule_id="RULE-WARN-40",
            priority=40,
            action="WARN",
            airspace_zone="*",
            airframe_models=("T50",),
            mod_tags=("third_party_blade",),
            effective_from="2026-01-01T00:00:00Z",
            effective_until=None,
            reason="Balance inspection advised",
        ),
    )


class TestAirspaceModBlocker(unittest.TestCase):
    def test_equal_priority_deny_overrides_allow_regardless_of_rule_order(self) -> None:
        """Equal-priority DENY beats ALLOW deterministically under any rule list permutation."""
        rules_a = _build_rules()
        rules_b = tuple(reversed(rules_a))

        dec_a = arbitrate_airspace_rules(
            rules=rules_a,
            airframe_model="T50",
            airspace_zone="HEILONGJIANG-NORTH",
            mod_tags=("overload_tank",),
            query_time="2026-06-15T06:30:00Z",
        )
        dec_b = arbitrate_airspace_rules(
            rules=rules_b,
            airframe_model="T50",
            airspace_zone="HEILONGJIANG-NORTH",
            mod_tags=("overload_tank",),
            query_time="2026-06-15T06:30:00Z",
        )
        self.assertEqual(dec_a.action, "DENY")
        self.assertEqual(dec_a.winning_rule_id, "RULE-CAAC-DENY-90")
        self.assertEqual(dec_a, dec_b)

    def test_half_open_effective_window_exact_start_and_end_boundaries(self) -> None:
        """Rule active at exact effective_from, inactive at exact effective_until across timezones."""
        rf_rule = _build_rules()[2]  # [2026-05-01T00:00:00Z, 2026-11-01T00:00:00Z)
        self.assertFalse(is_rule_active_at(rf_rule, "2026-04-30T23:59:59Z"))
        self.assertTrue(is_rule_active_at(rf_rule, "2026-05-01T00:00:00Z"))
        # Equivalent UTC instant written in +08:00 timezone: 2026-05-01T08:00:00+08:00 == 2026-05-01T00:00:00Z
        self.assertTrue(is_rule_active_at(rf_rule, "2026-05-01T08:00:00+08:00"))
        # Exact upper boundary must be excluded (half-open)
        self.assertFalse(is_rule_active_at(rf_rule, "2026-11-01T00:00:00Z"))
        self.assertFalse(is_rule_active_at(rf_rule, "2026-11-01T08:00:00+08:00"))

    def test_expired_ban_does_not_block_after_effective_until(self) -> None:
        """Once effective_until is reached, expired DENY rule no longer blocks part."""
        dec_active = arbitrate_airspace_rules(
            rules=_build_rules(),
            airframe_model="T50",
            airspace_zone="AIRPORT-BUFFER-5KM",
            mod_tags=("high_power_rf",),
            query_time="2026-10-31T23:59:59Z",
        )
        dec_expired = arbitrate_airspace_rules(
            rules=_build_rules(),
            airframe_model="T50",
            airspace_zone="AIRPORT-BUFFER-5KM",
            mod_tags=("high_power_rf",),
            query_time="2026-11-01T00:00:00Z",
        )
        self.assertEqual(dec_active.action, "DENY")
        self.assertEqual(dec_expired.action, "ALLOW")
        self.assertIn("RULE-TEMP-RF-75", dec_expired.expired_rule_ids)

    def test_filter_blocks_banned_sku_firmware_mismatch_and_keeps_warn_part(self) -> None:
        snap = FirmwareGateSnapshot(
            policy_key="ag-drone-compat-default",
            version=3,
            config_digest="digest-v3",
            airframe_firmware_rules={
                "T50": AirframeFirmwareRule("T50", "01.02.0400", "02.08.9999", (52.0,))
            },
            banned_mod_skus=("MOD-RNG-9000",),
            airspace_ban_rules=_build_rules(),
        )
        merged = MergedRecallResult(
            query_id="Q-M4-01",
            policy_version=3,
            config_digest="digest-v3",
            candidates=(
                MergedPartCandidate("MOD-RNG-9000", "增程改件", "mod_kit", 0.95, 1, {}, {}, {}, ("airframe_bm25",)),
                MergedPartCandidate("OEM-OLD-FW", "旧固件电调", "esc", 0.85, 2, {}, {}, {}, ("airframe_bm25",)),
                MergedPartCandidate("TP-BLADE", "副厂桨叶", "blade", 0.80, 3, {}, {}, {}, ("compat_vector",)),
            ),
        )
        catalog = {
            "MOD-RNG-9000": PartComplianceMeta("MOD-RNG-9000", "增程改件", "mod_kit", ("T50",), "01.02.0400", "02.08.9999", ("unverified_range_extender",), 52.0, True),
            "OEM-OLD-FW": PartComplianceMeta("OEM-OLD-FW", "旧固件电调", "esc", ("T50",), "01.00.0000", "01.02.0000", ("oem_standard",), 52.0, False),
            "TP-BLADE": PartComplianceMeta("TP-BLADE", "副厂桨叶", "blade", ("T50",), "01.02.0400", "02.08.9999", ("third_party_blade",), 52.0, False),
        }
        svc = AirspaceModBlockerService()
        res = svc.filter_merged_candidates(
            merged=merged,
            catalog_meta=catalog,
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_snapshot=snap,
            query_time="2026-06-15T06:30:00Z",
        )
        self.assertEqual(len(res.approved_parts), 1)
        self.assertEqual(res.approved_parts[0].sku, "TP-BLADE")
        self.assertEqual(res.approved_parts[0].compliance_action, "WARN")
        self.assertEqual(len(res.blocked_tickets), 2)
        categories = {t.sku: t.block_category for t in res.blocked_tickets}
        self.assertEqual(categories["MOD-RNG-9000"], "banned_mod_sku")
        self.assertEqual(categories["OEM-OLD-FW"], "firmware_incompatible")

    def test_voltage_gate_mismatch_and_missing_metadata_fail_closed(self) -> None:
        snap = FirmwareGateSnapshot(
            policy_key="ag-drone-compat-default",
            version=1,
            config_digest="d1",
            airframe_firmware_rules={
                "T50": AirframeFirmwareRule("T50", "01.02.0400", "02.08.9999", (52.0,))
            },
            banned_mod_skus=(),
            airspace_ban_rules=(),
        )
        merged = MergedRecallResult(
            query_id="Q-M4-FAILCLOSED",
            policy_version=1,
            config_digest="d1",
            candidates=(
                MergedPartCandidate("PART-48V", "48V件", "nozzle", 0.9, 1, {}, {}, {}, ("compat_vector",)),
                MergedPartCandidate("PART-UNKNOWN", "缺失元数据件", "esc", 0.8, 2, {}, {}, {}, ("airframe_bm25",)),
            ),
        )
        catalog = {
            "PART-48V": PartComplianceMeta("PART-48V", "48V件", "nozzle", ("T50",), "01.02.0400", "02.08.9999", (), 48.0, False),
        }
        res = AirspaceModBlockerService().filter_merged_candidates(
            merged=merged,
            catalog_meta=catalog,
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_snapshot=snap,
            query_time="2026-06-15T06:30:00Z",
        )
        self.assertEqual(len(res.approved_parts), 0)
        self.assertEqual(len(res.blocked_tickets), 2)
        cats = {t.sku: t.block_category for t in res.blocked_tickets}
        self.assertEqual(cats["PART-48V"], "voltage_gate_mismatch")
        self.assertEqual(cats["PART-UNKNOWN"], "missing_compliance_metadata")

    def test_higher_priority_rule_beats_lower_priority_regardless_of_action(self) -> None:
        rules = (
            AirspaceRuleRecord("R-LOW-DENY", 50, "DENY", "*", ("T50",), ("oem_standard",), "2025-01-01T00:00:00Z", None, "Low deny"),
            AirspaceRuleRecord("R-HIGH-ALLOW", 80, "ALLOW", "ZONE-A", ("T50",), ("oem_standard",), "2025-01-01T00:00:00Z", None, "High allow"),
        )
        dec = arbitrate_airspace_rules(rules, "T50", "ZONE-A", ("oem_standard",), "2026-06-15T00:00:00Z")
        self.assertEqual(dec.action, "ALLOW")
        self.assertEqual(dec.winning_rule_id, "R-HIGH-ALLOW")


if __name__ == "__main__":
    unittest.main()
