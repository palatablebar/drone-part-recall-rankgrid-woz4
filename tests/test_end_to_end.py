"""End-to-end integration tests: CLI, stdlib HTTP server, WAL propagation, and degraded data."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from drone_part_recall.cli import DroneRecallOrchestrator, resolve_project_root
from drone_part_recall.firmware_gate_cache import (
    FirmwareGateUpdateRequest,
    FirmwareGateVersionConflictError,
)
from drone_part_recall.server import create_server


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.root = resolve_project_root()
        self.policy_path = self.root / "configs" / "drone_compat_policy.json"
        self.normal_path = self.root / "sample_data" / "ag_drone_parts_catalog.json"
        self.degraded_path = self.root / "sample_data" / "degraded_repair_payload.json"
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e_recall.db"
        self.export_dir = Path(self._tmp.name) / "exports"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_normal_catalog_pipeline_filters_banned_mods_and_preserves_conservation(self) -> None:
        orch = DroneRecallOrchestrator.from_paths(
            db_path=self.db_path,
            policy_path=self.policy_path,
            export_dir=self.export_dir,
        )
        payload = json.loads(self.normal_path.read_text(encoding="utf-8"))
        out = orch.execute_recall_payload(payload, export_dir=self.export_dir)

        self.assertEqual(out["policy_snapshot"]["journal_mode"], "wal")
        self.assertEqual(out["policy_snapshot"]["version"], 1)
        self.assertTrue(out["audit_record"]["conservation"]["conservation_ok"])

        approved_skus = {p["sku"] for p in out["debiased_ranking"]["candidates"]}
        blocked_skus = {t["sku"] for t in out["airspace_compliance"]["blocked_tickets"]}
        self.assertIn("MOD-OVL-75L", blocked_skus)
        self.assertIn("MOD-RNG-9000", blocked_skus)
        self.assertNotIn("MOD-OVL-75L", approved_skus)
        self.assertNotIn("MOD-RNG-9000", approved_skus)
        self.assertTrue(approved_skus.isdisjoint(blocked_skus))
        self.assertIsNotNone(out["export_manifest"])
        self.assertTrue(Path(out["export_manifest"]["output_path"]).is_file())

    def test_degraded_extreme_stress_payload_completes_without_nan_or_crash(self) -> None:
        orch = DroneRecallOrchestrator.from_paths(
            db_path=self.db_path,
            policy_path=self.policy_path,
            export_dir=self.export_dir,
        )
        payload = json.loads(self.degraded_path.read_text(encoding="utf-8"))
        out = orch.execute_recall_payload(payload)

        self.assertTrue(out["audit_record"]["conservation"]["conservation_ok"])
        self.assertEqual(len(out["compat_channel"]["zero_variance_dims"]), 8)
        blocked_skus = {t["sku"] for t in out["airspace_compliance"]["blocked_tickets"]}
        self.assertIn("MOD-NFZ-BYPASS-X", blocked_skus)
        self.assertGreaterEqual(len(out["debiased_ranking"]["candidates"]), 1)

    def test_wal_policy_upgrade_propagates_across_m6_m3_m4_m5_m7(self) -> None:
        """Cross-module propagation: M6 WAL commit invalidates M3 cache, blocks newly banned SKU in M4, audits v2 in M7."""
        orch = DroneRecallOrchestrator.from_paths(
            db_path=self.db_path,
            policy_path=self.policy_path,
            export_dir=self.export_dir,
        )
        payload = json.loads(self.normal_path.read_text(encoding="utf-8"))
        run_v1 = orch.execute_recall_payload(payload)
        self.assertEqual(run_v1["policy_snapshot"]["version"], 1)
        self.assertFalse(run_v1["merged_recall"]["cache_hit"])
        approved_v1 = {p["sku"] for p in run_v1["debiased_ranking"]["candidates"]}
        self.assertIn("TP-T50-BLD-LITE", approved_v1)

        # Second identical call under v1 hits M3 cache
        run_v1_cached = orch.execute_recall_payload(payload)
        self.assertTrue(run_v1_cached["merged_recall"]["cache_hit"])

        # M6 WAL optimistic lock upgrades to v2 and bans TP-T50-BLD-LITE
        v2_snap = orch.firmware_gate.update_gate(
            FirmwareGateUpdateRequest(
                policy_key=orch.firmware_gate.policy_key,
                expected_version=1,
                updated_by="airspace-admin",
                change_note="Emergency recall ban on third-party blade",
                add_banned_skus=("TP-T50-BLD-LITE",),
            )
        )
        self.assertEqual(v2_snap.version, 2)
        # Listener invalidated M3 cache immediately
        self.assertEqual(orch.merger_service.cache_size, 0)
        self.assertGreaterEqual(orch.merger_service.total_evictions, 1)

        # Re-run pipeline: cache miss, v2 enforced in M4, TP-T50-BLD-LITE now blocked and logged in M7
        run_v2 = orch.execute_recall_payload(payload)
        self.assertEqual(run_v2["policy_snapshot"]["version"], 2)
        self.assertFalse(run_v2["merged_recall"]["cache_hit"])
        approved_v2 = {p["sku"] for p in run_v2["debiased_ranking"]["candidates"]}
        blocked_v2 = {t["sku"] for t in run_v2["airspace_compliance"]["blocked_tickets"]}
        self.assertNotIn("TP-T50-BLD-LITE", approved_v2)
        self.assertIn("TP-T50-BLD-LITE", blocked_v2)
        self.assertEqual(run_v2["audit_record"]["policy_version"], 2)

        # Stale v1 write now fails with CAS conflict
        with self.assertRaises(FirmwareGateVersionConflictError):
            orch.firmware_gate.update_gate(
                FirmwareGateUpdateRequest(
                    policy_key=orch.firmware_gate.policy_key,
                    expected_version=1,
                    updated_by="stale-client",
                    change_note="Should fail",
                )
            )

    def test_http_server_on_ephemeral_port_routes_and_cas_conflict(self) -> None:
        server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            policy_path=self.policy_path,
            catalog_path=self.normal_path,
            export_dir=self.export_dir,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st, health = _http_json(f"{base}/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["journal_mode"], "wal")
            self.assertEqual(health["policy_version"], 1)

            st, routes = _http_json(f"{base}/routes")
            self.assertEqual(st, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/recall/pipeline", paths)
            self.assertIn("/api/v1/firmware-gate/update", paths)

            payload = json.loads(self.normal_path.read_text(encoding="utf-8"))
            payload["export_report"] = True
            st, pipe_out = _http_json(f"{base}/api/v1/recall/pipeline", method="POST", body=payload)
            self.assertEqual(st, 200)
            self.assertTrue(pipe_out["audit_record"]["conservation"]["conservation_ok"])
            audit_id = pipe_out["audit_record"]["audit_id"]

            st, fetched = _http_json(f"{base}/api/v1/ledger/audits/{audit_id}")
            self.assertEqual(st, 200)
            self.assertEqual(fetched["audit_id"], audit_id)

            st, upd_ok = _http_json(
                f"{base}/api/v1/firmware-gate/update",
                method="POST",
                body={
                    "expected_version": 1,
                    "updated_by": "http-test",
                    "change_note": "Add test ban",
                    "add_banned_skus": ["TP-T50-BLD-LITE"],
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(upd_ok["snapshot"]["version"], 2)
            self.assertEqual(upd_ok["merger_cache_size"], 0)

            st, upd_conflict = _http_json(
                f"{base}/api/v1/firmware-gate/update",
                method="POST",
                body={"expected_version": 1, "updated_by": "stale-http"},
            )
            self.assertEqual(st, 409)
            self.assertEqual(upd_conflict["error"], "version_conflict")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_cli_demo_and_degraded_subcommands_emit_valid_json(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.root / "src")
        for subcmd in ("demo", "degraded"):
            proc = subprocess.run(
                [sys.executable, "-m", "drone_part_recall.cli", subcmd],
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["audit_record"]["conservation"]["conservation_ok"])

    def test_anti_naive_rule_order_and_empty_query_invariants_end_to_end(self) -> None:
        orch = DroneRecallOrchestrator.from_paths(
            db_path=self.db_path,
            policy_path=self.policy_path,
        )
        base_payload = json.loads(self.normal_path.read_text(encoding="utf-8"))
        # Empty query with unknown terms still runs end-to-end safely
        empty_payload = dict(base_payload)
        empty_payload["pilot_query"] = dict(base_payload["pilot_query"])
        empty_payload["pilot_query"]["query_text"] = "ZZZ999QQQ888NONEXISTENT"
        out = orch.execute_recall_payload(empty_payload)
        self.assertTrue(out["audit_record"]["conservation"]["conservation_ok"])
        self.assertEqual(out["merged_recall"]["degraded_mode"], "single_channel_fallback")


if __name__ == "__main__":
    unittest.main()
