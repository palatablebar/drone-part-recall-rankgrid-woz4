"""Pure Python 3.11 stdlib ThreadingHTTPServer exposing M1..M7 recall and compliance APIs."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from drone_part_recall.airframe_term_fetch import AirframeTermQuery
from drone_part_recall.cli import DroneRecallOrchestrator, resolve_project_root
from drone_part_recall.compat_embed_fetch import CompatEmbedQuery
from drone_part_recall.firmware_gate_cache import (
    FirmwareGateUpdateRequest,
    FirmwareGateVersionConflictError,
)


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness, WAL mode, and active policy version"},
    {"method": "GET", "path": "/routes", "summary": "List registered JSON API routes"},
    {"method": "GET", "path": "/api/v1/firmware-gate", "summary": "Read active M6 firmware gate snapshot and history"},
    {"method": "POST", "path": "/api/v1/firmware-gate/update", "summary": "Apply M6 CAS update and invalidate M3 cache"},
    {"method": "POST", "path": "/api/v1/bm25/search", "summary": "Run M1 BM25 lexical recall with stable softmax"},
    {"method": "POST", "path": "/api/v1/compat/search", "summary": "Run M2 Welford compatibility vector search"},
    {"method": "POST", "path": "/api/v1/recall/pipeline", "summary": "Run full M1+M2+M6->M3->M4->M5->M7 pipeline"},
    {"method": "GET", "path": "/api/v1/ledger/audits", "summary": "List persisted M7 recall audit records"},
    {"method": "GET", "path": "/api/v1/ledger/tickets", "summary": "List persisted M7 blocked-mod tickets"},
)


class DroneRecallHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared DroneRecallOrchestrator instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        orchestrator: DroneRecallOrchestrator,
        export_dir: Path | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.export_dir = export_dir
        super().__init__(server_address, DroneRecallRequestHandler)


class DroneRecallRequestHandler(BaseHTTPRequestHandler):
    """JSON request handler routing GET/POST calls to M1..M7 facades."""

    server: DroneRecallHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query_params = parse_qs(parsed.query)
        orch = self.server.orchestrator

        try:
            if path == "/healthz":
                snap = orch.firmware_gate.get_active_snapshot(refresh=True)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "journal_mode": orch.database.journal_mode(),
                        "policy_key": snap.policy_key,
                        "policy_version": snap.version,
                        "config_digest": snap.config_digest,
                        "indexed_parts": orch.bm25_service.document_count,
                        "merger_cache_size": orch.merger_service.cache_size,
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
                return

            if path == "/api/v1/firmware-gate":
                snap = orch.firmware_gate.get_active_snapshot(refresh=True)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "snapshot": snap.to_dict(),
                        "history": orch.firmware_gate.list_version_history(),
                    },
                )
                return

            if path == "/api/v1/ledger/audits":
                limit = int((query_params.get("limit") or ["20"])[0])
                self._send_json(
                    HTTPStatus.OK,
                    {"audits": orch.ledger_service.list_recent_audits(limit=limit)},
                )
                return

            if path.startswith("/api/v1/ledger/audits/"):
                audit_id = path.rsplit("/", 1)[-1]
                record = orch.ledger_service.get_audit_record(audit_id)
                if record is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "audit_not_found", "audit_id": audit_id})
                    return
                self._send_json(HTTPStatus.OK, record)
                return

            if path == "/api/v1/ledger/tickets":
                limit = int((query_params.get("limit") or ["50"])[0])
                audit_id = (query_params.get("audit_id") or [None])[0]
                self._send_json(
                    HTTPStatus.OK,
                    {"tickets": orch.ledger_service.list_blocked_tickets(audit_id=audit_id, limit=limit)},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "detail": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        orch = self.server.orchestrator

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return

        try:
            if path == "/api/v1/bm25/search":
                query = AirframeTermQuery(
                    query_id=str(body.get("query_id", "HTTP-BM25-001")),
                    query_text=str(body.get("query_text", "")),
                    airframe_model=str(body.get("airframe_model", "T50")),
                    top_k=int(body.get("top_k", 8)),
                )
                result = orch.bm25_service.search(query)
                self._send_json(HTTPStatus.OK, result.to_dict())
                return

            if path == "/api/v1/compat/search":
                query = CompatEmbedQuery(
                    query_id=str(body.get("query_id", "HTTP-COMPAT-001")),
                    airframe_model=str(body.get("airframe_model", "T50")),
                    target_specs=dict(body.get("target_specs") or {"rated_voltage_v": 52.0}),
                    top_k=int(body.get("top_k", 8)),
                )
                result = orch.compat_service.search(query)
                self._send_json(HTTPStatus.OK, result.to_dict())
                return

            if path == "/api/v1/firmware-gate/update":
                if "expected_version" not in body:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "missing_expected_version"},
                    )
                    return
                req = FirmwareGateUpdateRequest(
                    policy_key=str(body.get("policy_key") or orch.firmware_gate.policy_key),
                    expected_version=int(body["expected_version"]),
                    updated_by=str(body.get("updated_by", "http-operator")),
                    change_note=str(body.get("change_note", "HTTP firmware gate update")),
                    add_banned_skus=tuple(body.get("add_banned_skus") or ()),
                    remove_banned_skus=tuple(body.get("remove_banned_skus") or ()),
                    firmware_rule_overrides=dict(body.get("firmware_rule_overrides") or {}),
                    add_airspace_rules=tuple(body.get("add_airspace_rules") or ()),
                    channel_weight_overrides=dict(body.get("channel_weight_overrides") or {}),
                )
                try:
                    updated = orch.firmware_gate.update_gate(req)
                except FirmwareGateVersionConflictError as exc:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "error": "version_conflict",
                            "message": str(exc),
                            "expected_version": exc.expected_version,
                            "actual_version": exc.actual_version,
                        },
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "snapshot": updated.to_dict(),
                        "merger_cache_size": orch.merger_service.cache_size,
                        "merger_total_evictions": orch.merger_service.total_evictions,
                    },
                )
                return

            if path == "/api/v1/recall/pipeline":
                should_export = bool(body.get("export_report", False))
                exp_dir = self.server.export_dir if should_export else None
                result = orch.execute_recall_payload(body, export_dir=exp_dir)
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "detail": str(exc)})


def create_server(
    host: str,
    port: int,
    db_path: str | Path,
    policy_path: str | Path,
    catalog_path: str | Path | None = None,
    export_dir: str | Path | None = None,
) -> DroneRecallHttpServer:
    orch = DroneRecallOrchestrator.from_paths(
        db_path=db_path,
        policy_path=policy_path,
        catalog_path=catalog_path,
        export_dir=export_dir,
    )
    return DroneRecallHttpServer(
        (host, port),
        orchestrator=orch,
        export_dir=Path(export_dir) if export_dir else None,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    root = resolve_project_root()
    parser = argparse.ArgumentParser(
        prog="drone-part-recall-server",
        description="Stdlib HTTP server for agricultural drone spare-part recall and compliance",
    )
    parser.add_argument("--host", default=os.environ.get("DRONE_RECALL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DRONE_RECALL_PORT", "8000")))
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.environ.get("DRONE_RECALL_DB_PATH", "/tmp/drone_part_recall.db")),
    )
    parser.add_argument(
        "--policy-path",
        type=Path,
        default=Path(
            os.environ.get(
                "DRONE_RECALL_POLICY_PATH",
                str(root / "configs" / "drone_compat_policy.json"),
            )
        ),
    )
    parser.add_argument(
        "--catalog-path",
        type=Path,
        default=root / "sample_data" / "ag_drone_parts_catalog.json",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path(os.environ.get("DRONE_RECALL_EXPORT_DIR", "/tmp/drone_recall_exports")),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        policy_path=args.policy_path,
        catalog_path=args.catalog_path,
        export_dir=args.export_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
