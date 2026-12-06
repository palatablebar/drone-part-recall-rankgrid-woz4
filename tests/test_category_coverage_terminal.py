"""Tests for the coverage-aware terminal ranking of a repair spare-part bundle."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from drone_part_recall.airspace_mod_blocker import PartComplianceMeta
from drone_part_recall.airspace_mod_blocker.contracts import (
    AirspaceBlockResult,
    ApprovedPartCandidate,
)
from drone_part_recall.cli import DroneRecallOrchestrator, resolve_project_root
from drone_part_recall.compat_embed_fetch.contracts import (
    CompatEmbedHit,
    CompatEmbedResult,
    WelfordFeatureStats,
)
from drone_part_recall.firmware_gate_cache.contracts import FirmwareGateSnapshot
from drone_part_recall.part_channel_merger import (
    ChannelCandidate,
    MergerConfig,
    PartChannelMergerService,
)
from drone_part_recall.part_channel_merger.coverage_ranker import (
    infer_requested_categories,
    plan_category_coverage,
)
from drone_part_recall.pilot_click_debias import (
    IpsDebiasConfig,
    PilotClickDebiasService,
    PilotClickExposureLog,
)


def _snapshot(digest: str = "digest-v1", version: int = 1) -> FirmwareGateSnapshot:
    return FirmwareGateSnapshot(
        policy_key="ag-drone-compat-default",
        version=version,
        config_digest=digest,
        airframe_firmware_rules={},
        banned_mod_skus=(),
        airspace_ban_rules=(),
        channel_weights={"airframe_bm25": 0.52, "compat_vector": 0.48},
    )


def _approved_block(skus: tuple[tuple[str, str], ...]) -> AirspaceBlockResult:
    parts = tuple(
        ApprovedPartCandidate(sku, f"{category}-{sku}", category, 0.9, i + 1, ("airframe_bm25",), "ALLOW", "R1")
        for i, (sku, category) in enumerate(skus)
    )
    return AirspaceBlockResult(
        query_id="Q-COV",
        airframe_model="T50",
        firmware_version="01.04.0200",
        airspace_zone="HEILONGJIANG-NORTH",
        policy_version=1,
        config_digest="digest-v1",
        evaluated_at="2026-06-15T06:30:00Z",
        approved_parts=parts,
        blocked_tickets=(),
        input_candidate_count=len(parts),
    )


def _degenerate_compat_result(skus: tuple[str, ...], category: str, score: float) -> CompatEmbedResult:
    stats = tuple(
        WelfordFeatureStats(name, 3, 52.0, 0.0, 0.0, True)
        for name in ("rated_voltage_v", "max_current_a", "mount_pitch_mm")
    )
    hits = tuple(
        CompatEmbedHit(sku, f"{category}-{sku}", category, 0.0, score, score, 0.0, i + 1)
        for i, sku in enumerate(skus)
    )
    return CompatEmbedResult(
        query_id="Q-ZERO",
        channel_name="compat_vector",
        hits=hits,
        feature_stats=stats,
        zero_variance_dims=tuple(stat.feature_name for stat in stats),
    )


class TestCoveragePlanner(unittest.TestCase):
    def test_infers_requested_categories_from_mixed_query(self) -> None:
        self.assertEqual(
            infer_requested_categories("T50 离心喷头 无刷电调 52V 折叠桨叶 维修"),
            ("nozzle", "esc", "blade"),
        )
        self.assertEqual(infer_requested_categories("ZZZ999"), ())
        self.assertEqual(infer_requested_categories(""), ())

    def test_planner_keeps_top_part_and_bounds_single_category_share(self) -> None:
        ordered = [(f"ESC-{i}", "esc") for i in range(8)] + [
            ("NOZ-1", "nozzle"),
            ("BLD-1", "blade"),
            ("PMP-1", "pump"),
        ]
        plan = plan_category_coverage(ordered, front_size=5, requested_categories=("nozzle", "blade"))
        self.assertEqual(plan.front_indices[0], 0)
        front_categories = [ordered[idx][1] for idx in plan.front_indices]
        self.assertEqual(front_categories.count("esc"), plan.category_cap)
        self.assertIn("nozzle", front_categories)
        self.assertIn("blade", front_categories)
        self.assertIn("pump", front_categories)
        for entry in plan.category_summary:
            self.assertLessEqual(entry.share, 0.5 + 1e-9)
        self.assertEqual(plan.uncovered_requested, ())
        self.assertEqual(len(plan.final_indices), len(ordered))

    def test_planner_reports_requested_category_absent_from_catalog(self) -> None:
        ordered = [("A", "esc"), ("B", "esc"), ("C", "esc")]
        plan = plan_category_coverage(ordered, front_size=3, requested_categories=("esc", "nozzle"))
        self.assertEqual(plan.uncovered_requested, ("nozzle",))
        self.assertEqual(plan.final_indices, (0, 1, 2))

    def test_planner_empty_input_returns_empty_plan(self) -> None:
        plan = plan_category_coverage([], front_size=5, requested_categories=("nozzle",))
        self.assertEqual(plan.front_indices, ())
        self.assertEqual(plan.category_summary, ())


class TestTerminalRankingCoverage(unittest.TestCase):
    def test_terminal_front_page_is_not_occupied_by_one_category(self) -> None:
        block = _approved_block(
            (
                ("SKU-ESC-1", "esc"),
                ("SKU-ESC-2", "esc"),
                ("SKU-ESC-3", "esc"),
                ("SKU-ESC-4", "esc"),
                ("SKU-NOZ-1", "nozzle"),
                ("SKU-BLD-1", "blade"),
            )
        )
        svc = PilotClickDebiasService(IpsDebiasConfig(terminal_page_size=4, max_category_share=0.5))
        res = svc.debias_approved_parts(
            block,
            (),
            query_text="T50 喷头 电调 桨叶 维修",
        )
        front = [c for c in res.candidates if not c.is_alternate]
        self.assertLessEqual(sum(1 for c in front if c.category == "esc"), 2)
        self.assertIn("nozzle", {c.category for c in front})
        self.assertIn("blade", {c.category for c in front})
        # Most relevant single part still leads the terminal page.
        self.assertEqual(res.candidates[0].sku, "SKU-ESC-1")
        # Candidate count is conserved; displaced parts survive as ranked alternates.
        self.assertEqual(len(res.candidates), 6)
        self.assertTrue(any(c.is_alternate for c in res.candidates))
        self.assertTrue(all(c.final_rank == i for i, c in enumerate(res.candidates, start=1)))

    def test_requested_category_without_hit_is_surfaced_not_faked(self) -> None:
        block = _approved_block((("SKU-ESC-1", "esc"), ("SKU-NOZ-1", "nozzle")))
        res = PilotClickDebiasService().debias_approved_parts(
            block,
            (),
            query_text="T50 桨叶 维修",
        )
        self.assertEqual(res.uncovered_categories, ("blade",))
        self.assertNotIn("blade", {c.category for c in res.candidates})

    def test_zero_variance_compat_channel_does_not_outweigh_text_recall(self) -> None:
        """An all-zero-variance vector channel must not displace a stronger lexical hit."""
        svc = PartChannelMergerService(MergerConfig())
        channels = {
            "airframe_bm25": [
                ChannelCandidate("SKU-TXT-STRONG", "强文本命中", "nozzle", "airframe_bm25", 12.0),
                ChannelCandidate("SKU-TXT-WEAK", "弱文本命中", "esc", "airframe_bm25", 0.5),
            ],
            "compat_vector": [
                ChannelCandidate("SKU-TXT-WEAK", "弱文本命中", "esc", "compat_vector", 0.9),
                ChannelCandidate("SKU-VEC-ONLY", "仅向量命中", "pump", "compat_vector", 0.9),
            ],
        }
        auto = svc.merge_raw_channels("Q-ZERO-AUTO", channels, _snapshot(), top_k=3, use_cache=False)
        full = svc.merge_raw_channels(
            "Q-ZERO-FULL",
            channels,
            _snapshot(),
            top_k=3,
            use_cache=False,
            channel_reliability={"compat_vector": 1.0},
        )
        self.assertLess(auto.channel_reliability["compat_vector"], 1.0)
        self.assertEqual(full.channel_reliability["compat_vector"], 1.0)
        self.assertEqual(auto.candidates[0].sku, "SKU-TXT-STRONG")
        self.assertEqual(full.candidates[0].sku, "SKU-TXT-WEAK")

        # The empirical zero-variance signal reported by M2 triggers the same safeguard.
        degenerate = _degenerate_compat_result(("SKU-TXT-WEAK", "SKU-VEC-ONLY"), "esc", 0.9)
        via_m2 = svc.merge_channel_results(
            query_id="Q-ZERO-M2",
            bm25_result=None,
            compat_result=degenerate,
            policy_snapshot=_snapshot(),
            use_cache=False,
        )
        self.assertLess(via_m2.channel_reliability["compat_vector"], 1.0)

    def test_catalog_category_change_recomputes_coverage_without_stale_cache(self) -> None:
        root = resolve_project_root()
        payload = json.loads(
            (root / "sample_data" / "ag_drone_parts_catalog.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as tmp:
            orch = DroneRecallOrchestrator.from_paths(
                db_path=Path(tmp) / "coverage.db",
                policy_path=root / "configs" / "drone_compat_policy.json",
            )
            first = orch.execute_recall_payload(payload)
            self.assertFalse(first["merged_recall"]["cache_hit"])
            original = orch.execute_recall_payload(payload)
            self.assertTrue(original["merged_recall"]["cache_hit"])

            changed = json.loads(json.dumps(payload))
            for part in changed["catalog_parts"]:
                if part["sku"] == "OEM-T40-PMP-IMP":
                    part["category"] = "nozzle"
            after = orch.execute_recall_payload(changed)
            self.assertFalse(after["merged_recall"]["cache_hit"])
            nozzle_rows = [
                row for row in after["debiased_ranking"]["category_coverage"] if row["category"] == "nozzle"
            ]
            self.assertGreaterEqual(nozzle_rows[0]["total_count"], 2)
            self.assertTrue(after["audit_record"]["conservation"]["conservation_ok"])


if __name__ == "__main__":
    unittest.main()
