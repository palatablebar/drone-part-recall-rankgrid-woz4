"""CLI entrypoint and end-to-end orchestrator for agricultural drone spare-part recall."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping

from drone_part_recall.airframe_term_fetch import (
    AirframePartDocument,
    AirframeTermFetchService,
    AirframeTermQuery,
    Bm25HyperParams,
)
from drone_part_recall.airspace_mod_blocker import (
    AirspaceModBlockerService,
    PartComplianceMeta,
)
from drone_part_recall.compat_embed_fetch import (
    CompatEmbedFetchService,
    CompatEmbedQuery,
    PartCompatProfile,
)
from drone_part_recall.core.drone_wal_db import DroneWalDatabase
from drone_part_recall.firmware_gate_cache import (
    FirmwareGateCacheService,
    FirmwareGateSnapshot,
    FirmwareGateUpdateRequest,
    FirmwareGateVersionConflictError,
)
from drone_part_recall.part_channel_merger import (
    MergerConfig,
    PartChannelMergerService,
)
from drone_part_recall.part_channel_merger.coverage_ranker import (
    infer_requested_categories,
)
from drone_part_recall.pilot_click_debias import (
    IpsDebiasConfig,
    PilotClickDebiasService,
    PilotClickExposureLog,
)
from drone_part_recall.repair_recall_ledger import RepairRecallLedgerService


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class DroneRecallOrchestrator:
    """Wires M1..M7 through public service facades with version propagation and WAL auditing."""

    database: DroneWalDatabase
    firmware_gate: FirmwareGateCacheService
    bm25_service: AirframeTermFetchService
    compat_service: CompatEmbedFetchService
    merger_service: PartChannelMergerService
    blocker_service: AirspaceModBlockerService
    debias_service: PilotClickDebiasService
    ledger_service: RepairRecallLedgerService
    catalog_meta: dict[str, PartComplianceMeta]
    default_click_logs: tuple[PilotClickExposureLog, ...]

    @classmethod
    def from_paths(
        cls,
        db_path: str | Path,
        policy_path: str | Path,
        catalog_path: str | Path | None = None,
        export_dir: str | Path | None = None,
    ) -> "DroneRecallOrchestrator":
        policy_raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        db = DroneWalDatabase(db_path)

        gate_service = FirmwareGateCacheService(
            database=db,
            policy_key=str(policy_raw.get("policy_key", "ag-drone-compat-default")),
        )
        gate_service.bootstrap_from_dict(policy_raw)

        bm25_cfg = policy_raw.get("bm25") or {}
        bm25_params = Bm25HyperParams(
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
            softmax_temperature=float(bm25_cfg.get("softmax_temperature", 1.0)),
            max_score_cap=float(bm25_cfg.get("max_score_cap", 1_000_000.0)),
        )

        embed_cfg = policy_raw.get("compat_embed") or {}
        feature_order = tuple(embed_cfg.get("feature_order") or ())
        variance_eps = float(embed_cfg.get("variance_epsilon", 1e-12))

        merger_cfg = policy_raw.get("merger") or {}
        merger_service = PartChannelMergerService(
            MergerConfig(
                rrf_k=int(merger_cfg.get("rrf_k", 60)),
                quantile_weight=float(merger_cfg.get("quantile_weight", 0.55)),
                rrf_weight=float(merger_cfg.get("rrf_weight", 0.45)),
                default_channel_weights=dict(
                    merger_cfg.get("channel_weights")
                    or {"airframe_bm25": 0.52, "compat_vector": 0.48}
                ),
                cache_max_entries=int(merger_cfg.get("cache_max_entries", 256)),
                degenerate_channel_reliability=float(
                    merger_cfg.get("degenerate_channel_reliability", 0.25)
                ),
                max_category_share=float(merger_cfg.get("max_category_share", 0.5)),
            )
        )
        gate_service.register_invalidation_listener(merger_service.invalidate_for_policy)

        ips_cfg = policy_raw.get("ips_debias") or {}
        debias_service = PilotClickDebiasService(
            IpsDebiasConfig(
                min_propensity=float(ips_cfg.get("min_propensity", 0.05)),
                max_ips_weight=float(ips_cfg.get("max_ips_weight", 12.0)),
                position_decay_eta=float(ips_cfg.get("position_decay_eta", 0.65)),
                debias_blend_alpha=float(ips_cfg.get("debias_blend_alpha", 0.35)),
                terminal_page_size=int(ips_cfg.get("terminal_page_size", 5)),
                max_category_share=float(ips_cfg.get("max_category_share", 0.5)),
            )
        )

        bm25_service = AirframeTermFetchService(params=bm25_params)
        compat_service = CompatEmbedFetchService(
            feature_order=feature_order if feature_order else (
                "rated_voltage_v",
                "max_current_a",
                "mount_pitch_mm",
                "shaft_diameter_mm",
                "flow_rate_lpm",
                "connector_pins",
                "pwm_freq_hz",
                "ip_rating_code",
            ),
            variance_epsilon=variance_eps,
        )
        blocker_service = AirspaceModBlockerService()
        ledger_service = RepairRecallLedgerService(
            database=db,
            default_export_dir=export_dir,
        )

        orch = cls(
            database=db,
            firmware_gate=gate_service,
            bm25_service=bm25_service,
            compat_service=compat_service,
            merger_service=merger_service,
            blocker_service=blocker_service,
            debias_service=debias_service,
            ledger_service=ledger_service,
            catalog_meta={},
            default_click_logs=(),
        )
        if catalog_path is not None and Path(catalog_path).is_file():
            payload = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
            orch.load_catalog(
                parts_raw=payload.get("catalog_parts") or (),
                click_logs_raw=payload.get("click_logs") or (),
            )
        return orch

    def load_catalog(
        self,
        parts_raw: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        click_logs_raw: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    ) -> int:
        docs = [AirframePartDocument.from_dict(item) for item in parts_raw]
        profiles = [PartCompatProfile.from_dict(item) for item in parts_raw]
        self.catalog_meta = {
            item["sku"]: PartComplianceMeta.from_dict(item)
            for item in parts_raw
            if item.get("sku")
        }
        self.bm25_service.rebuild_index(docs)
        self.compat_service.rebuild_index(profiles)
        self.default_click_logs = tuple(
            PilotClickExposureLog.from_dict(log) for log in click_logs_raw
        )
        return len(docs)

    def execute_recall_payload(
        self,
        payload: Mapping[str, Any],
        export_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run M1+M2+M6 -> M3 -> M4 -> M5 -> M7 on a repair recall request payload."""
        if payload.get("catalog_parts"):
            self.load_catalog(
                parts_raw=list(payload.get("catalog_parts") or ()),
                click_logs_raw=list(payload.get("click_logs") or ()),
            )

        q = payload.get("pilot_query") or payload
        query_id = str(q.get("query_id", "QRY-ADHOC-001"))
        pilot_id = str(q.get("pilot_id", "PILOT-ANON"))
        airframe_model = str(q.get("airframe_model", "T50"))
        firmware_version = str(q.get("firmware_version", "01.04.0200"))
        query_text = str(q.get("query_text", ""))
        top_k = int(q.get("top_k", 8))
        terminal_page_size = int(q.get("terminal_page_size", top_k))
        target_specs = dict(q.get("target_specs") or {"rated_voltage_v": 52.0})
        airspace_zone = str(payload.get("airspace_zone", q.get("airspace_zone", "HEILONGJIANG-NORTH")))
        query_time = str(payload.get("query_time", q.get("query_time", "2026-06-15T06:30:00Z")))

        snapshot: FirmwareGateSnapshot = self.firmware_gate.get_active_snapshot(refresh=True)

        bm25_res = self.bm25_service.search(
            AirframeTermQuery(
                query_id=query_id,
                query_text=query_text,
                airframe_model=airframe_model,
                top_k=max(top_k, 10),
            )
        )
        compat_res = self.compat_service.search(
            CompatEmbedQuery(
                query_id=query_id,
                airframe_model=airframe_model,
                target_specs=target_specs,
                top_k=max(top_k, 10),
            )
        )
        requested_categories_raw = q.get("requested_categories")
        explicit_categories = (
            tuple(str(c) for c in requested_categories_raw)
            if requested_categories_raw is not None
            else None
        )
        inferred_categories = (
            explicit_categories
            if explicit_categories is not None
            else infer_requested_categories(query_text)
        )

        merged_res = self.merger_service.merge_channel_results(
            query_id=query_id,
            bm25_result=bm25_res,
            compat_result=compat_res,
            policy_snapshot=snapshot,
            top_k=top_k,
            use_cache=True,
            requested_categories=inferred_categories,
        )
        block_res = self.blocker_service.filter_merged_candidates(
            merged=merged_res,
            catalog_meta=self.catalog_meta,
            airframe_model=airframe_model,
            firmware_version=firmware_version,
            airspace_zone=airspace_zone,
            policy_snapshot=snapshot,
            query_time=query_time,
        )

        click_logs_in = payload.get("click_logs")
        logs = (
            tuple(PilotClickExposureLog.from_dict(x) for x in click_logs_in)
            if click_logs_in is not None
            else self.default_click_logs
        )
        debiased_res = self.debias_service.debias_approved_parts(
            block_result=block_res,
            click_logs=logs,
            query_text=query_text,
            page_size=terminal_page_size,
            requested_categories=inferred_categories,
        )
        audit_record = self.ledger_service.record_pipeline_audit(
            pilot_id=pilot_id,
            block_result=block_res,
            debiased_result=debiased_res,
            policy_snapshot=snapshot,
            strict_conservation=True,
        )

        export_manifest = None
        if export_dir is not None:
            export_manifest = self.ledger_service.export_audit_json(
                audit_record,
                export_dir=export_dir,
            ).to_dict()

        return {
            "scenario": str(payload.get("scenario", "custom_repair_recall")),
            "policy_snapshot": {
                "policy_key": snapshot.policy_key,
                "version": snapshot.version,
                "config_digest": snapshot.config_digest,
                "journal_mode": self.database.journal_mode(),
            },
            "bm25_channel": bm25_res.to_dict(),
            "compat_channel": compat_res.to_dict(),
            "merged_recall": merged_res.to_dict(),
            "airspace_compliance": block_res.to_dict(),
            "debiased_ranking": debiased_res.to_dict(),
            "audit_record": audit_record.to_dict(),
            "export_manifest": export_manifest,
        }


def _run_scenario_file(
    scenario_path: Path,
    policy_path: Path,
    db_path: Path | None,
    export_dir: Path | None,
) -> dict[str, Any]:
    payload = json.loads(scenario_path.read_text(encoding="utf-8"))
    if db_path is not None:
        orch = DroneRecallOrchestrator.from_paths(
            db_path=db_path,
            policy_path=policy_path,
            export_dir=export_dir,
        )
        return orch.execute_recall_payload(payload, export_dir=export_dir)

    with tempfile.TemporaryDirectory(prefix="drone_recall_cli_") as tmp_dir:
        tmp_db = Path(tmp_dir) / "recall_runtime.db"
        tmp_export = Path(tmp_dir) / "exports" if export_dir is None else export_dir
        orch = DroneRecallOrchestrator.from_paths(
            db_path=tmp_db,
            policy_path=policy_path,
            export_dir=tmp_export,
        )
        return orch.execute_recall_payload(payload, export_dir=export_dir)


def build_parser() -> argparse.ArgumentParser:
    root = resolve_project_root()
    parser = argparse.ArgumentParser(
        prog="drone-part-recall",
        description="Agricultural drone spare-part multi-channel recall and airspace compliance CLI",
    )
    parser.add_argument(
        "--policy-path",
        type=Path,
        default=root / "configs" / "drone_compat_policy.json",
        help="Path to drone compatibility policy JSON",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional SQLite WAL database path (uses ephemeral temp DB for demo/degraded if omitted)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_p = subparsers.add_parser("demo", help="Run normal agricultural spray repair recall scenario")
    demo_p.add_argument("--export-dir", type=Path, default=None)

    deg_p = subparsers.add_parser("degraded", help="Run dirty/degraded extreme-score stress scenario")
    deg_p.add_argument("--export-dir", type=Path, default=None)

    rec_p = subparsers.add_parser("recall", help="Run recall pipeline on custom JSON payload")
    rec_p.add_argument("--input", type=Path, required=True, help="Path to recall payload JSON")
    rec_p.add_argument("--export-dir", type=Path, default=None)

    upd_p = subparsers.add_parser(
        "update-firmware-gate",
        help="Bump firmware compatibility / banned-mod policy via SQLite WAL optimistic lock",
    )
    upd_p.add_argument("--expected-version", type=int, required=True)
    upd_p.add_argument("--add-banned-sku", action="append", default=[])
    upd_p.add_argument("--remove-banned-sku", action="append", default=[])
    upd_p.add_argument("--updated-by", type=str, default="cli-operator")
    upd_p.add_argument("--note", type=str, default="CLI firmware gate update")

    aud_p = subparsers.add_parser("audits", help="Inspect persisted recall audit records and tickets")
    aud_p.add_argument("--limit", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = resolve_project_root()

    if args.command == "demo":
        result = _run_scenario_file(
            scenario_path=root / "sample_data" / "ag_drone_parts_catalog.json",
            policy_path=args.policy_path,
            db_path=args.db_path,
            export_dir=args.export_dir,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "degraded":
        result = _run_scenario_file(
            scenario_path=root / "sample_data" / "degraded_repair_payload.json",
            policy_path=args.policy_path,
            db_path=args.db_path,
            export_dir=args.export_dir,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "recall":
        result = _run_scenario_file(
            scenario_path=args.input,
            policy_path=args.policy_path,
            db_path=args.db_path,
            export_dir=args.export_dir,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "update-firmware-gate":
        if args.db_path is None:
            print(json.dumps({"error": "--db-path is required for update-firmware-gate"}), file=sys.stderr)
            return 2
        orch = DroneRecallOrchestrator.from_paths(
            db_path=args.db_path,
            policy_path=args.policy_path,
        )
        req = FirmwareGateUpdateRequest(
            policy_key=orch.firmware_gate.policy_key,
            expected_version=args.expected_version,
            updated_by=args.updated_by,
            change_note=args.note,
            add_banned_skus=tuple(args.add_banned_sku),
            remove_banned_skus=tuple(args.remove_banned_sku),
        )
        try:
            snap = orch.firmware_gate.update_gate(req)
        except FirmwareGateVersionConflictError as exc:
            print(
                json.dumps(
                    {
                        "error": "version_conflict",
                        "message": str(exc),
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 1
        print(json.dumps(snap.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "audits":
        if args.db_path is None:
            print(json.dumps({"error": "--db-path is required for audits"}), file=sys.stderr)
            return 2
        orch = DroneRecallOrchestrator.from_paths(
            db_path=args.db_path,
            policy_path=args.policy_path,
        )
        output = {
            "audits": orch.ledger_service.list_recent_audits(limit=args.limit),
            "blocked_tickets": orch.ledger_service.list_blocked_tickets(limit=args.limit),
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
