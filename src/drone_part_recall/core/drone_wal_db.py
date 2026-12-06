"""SQLite WAL storage engine, UTC time helpers, and atomic JSON exporter."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any, Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS firmware_gate_policies (
    policy_key TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    config_digest TEXT NOT NULL,
    policy_json TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    change_note TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS firmware_gate_history (
    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    config_digest TEXT NOT NULL,
    policy_json TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    change_note TEXT NOT NULL,
    committed_at TEXT NOT NULL,
    UNIQUE(policy_key, version)
);

CREATE TABLE IF NOT EXISTS recall_audit_ledger (
    audit_id TEXT PRIMARY KEY,
    query_id TEXT NOT NULL,
    pilot_id TEXT NOT NULL,
    airframe_model TEXT NOT NULL,
    firmware_version TEXT NOT NULL,
    airspace_zone TEXT NOT NULL,
    policy_key TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    config_digest TEXT NOT NULL,
    merged_count INTEGER NOT NULL,
    approved_count INTEGER NOT NULL,
    blocked_count INTEGER NOT NULL,
    debiased_count INTEGER NOT NULL,
    conservation_ok INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blocked_mod_tickets (
    ticket_id TEXT PRIMARY KEY,
    audit_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    part_name TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    rule_id TEXT NOT NULL,
    block_category TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(audit_id) REFERENCES recall_audit_ledger(audit_id)
);

CREATE INDEX IF NOT EXISTS idx_audit_query_time
    ON recall_audit_ledger(query_id, recorded_at);

CREATE INDEX IF NOT EXISTS idx_tickets_audit
    ON blocked_mod_tickets(audit_id, sku);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ensure_utc_datetime(raw: str | datetime) -> datetime:
    if isinstance(raw, datetime):
        dt = raw
    else:
        text = str(raw).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_firmware_tuple(version_str: str) -> tuple[int, ...]:
    cleaned = str(version_str).strip().lstrip("vV")
    if not cleaned:
        return (0,)
    parts: list[int] = []
    for seg in cleaned.split("."):
        digits = "".join(ch for ch in seg if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(target_path: str | Path, payload: Any) -> Path:
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


class DroneWalDatabase:
    """Thread-safe SQLite WAL database wrapper for firmware gate and audit ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.initialize_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def initialize_schema(self) -> None:
        with self._lock:
            conn = self._open_connection()
            try:
                conn.executescript(SCHEMA_SQL)
            finally:
                conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            conn = self._open_connection()
            try:
                row = conn.execute("PRAGMA journal_mode;").fetchone()
                return str(row[0]).lower() if row else ""
            finally:
                conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._open_connection()
            try:
                yield conn
            finally:
                conn.close()

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._open_connection()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
