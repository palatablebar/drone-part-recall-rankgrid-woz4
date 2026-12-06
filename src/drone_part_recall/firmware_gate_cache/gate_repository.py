"""SQLite WAL repository for firmware compatibility gates with CAS optimistic locking."""

from __future__ import annotations

import json
from typing import Any, Mapping

from drone_part_recall.core.drone_wal_db import (
    DroneWalDatabase,
    canonical_sha256,
    utc_now_iso,
)
from drone_part_recall.firmware_gate_cache.contracts import (
    AirframeFirmwareRule,
    AirspaceRuleRecord,
    FirmwareGateSnapshot,
    FirmwareGateUpdateRequest,
    FirmwareGateVersionConflictError,
)


def compute_policy_digest(
    policy_key: str,
    version: int,
    payload: Mapping[str, Any],
) -> str:
    """Compute canonical SHA-256 digest driving downstream recall cache invalidation."""
    normalized = {
        "policy_key": policy_key,
        "version": int(version),
        "airframe_firmware_rules": dict(sorted((payload.get("airframe_firmware_rules") or {}).items())),
        "banned_mod_skus": sorted(set(str(s).strip() for s in (payload.get("banned_mod_skus") or ()))),
        "airspace_ban_rules": sorted(
            list(payload.get("airspace_ban_rules") or ()),
            key=lambda r: str(r.get("rule_id", "")),
        ),
        "channel_weights": {
            str(k): round(float(v), 6)
            for k, v in sorted((payload.get("channel_weights") or {}).items())
        },
    }
    return canonical_sha256(normalized)


def _snapshot_from_row(row: Mapping[str, Any]) -> FirmwareGateSnapshot:
    payload = json.loads(str(row["policy_json"]))
    fw_rules = {
        model: AirframeFirmwareRule.from_dict(model, spec)
        for model, spec in sorted((payload.get("airframe_firmware_rules") or {}).items())
    }
    banned = tuple(sorted(set(str(s).strip() for s in (payload.get("banned_mod_skus") or ()))))
    airspace_rules = tuple(
        AirspaceRuleRecord.from_dict(item) for item in (payload.get("airspace_ban_rules") or ())
    )
    weights = {
        str(k): float(v)
        for k, v in sorted((payload.get("channel_weights") or {}).items())
    }
    return FirmwareGateSnapshot(
        policy_key=str(row["policy_key"]),
        version=int(row["version"]),
        config_digest=str(row["config_digest"]),
        airframe_firmware_rules=fw_rules,
        banned_mod_skus=banned,
        airspace_ban_rules=airspace_rules,
        channel_weights=weights,
        updated_by=str(row["updated_by"]),
        change_note=str(row["change_note"]),
        updated_at=str(row["updated_at"]),
    )


class FirmwareGateRepository:
    """Persists firmware compatibility and banned-mod rules in SQLite WAL with CAS locks."""

    def __init__(self, database: DroneWalDatabase) -> None:
        self._db = database

    def seed_if_absent(
        self,
        policy_key: str,
        initial_payload: Mapping[str, Any],
        initial_version: int = 1,
        updated_by: str = "bootstrap",
        change_note: str = "Initial policy seed",
    ) -> FirmwareGateSnapshot:
        """Insert initial policy snapshot atomically if not already persisted."""
        with self._db.write_transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM firmware_gate_policies WHERE policy_key = ?",
                (policy_key,),
            ).fetchone()
            if existing is not None:
                return _snapshot_from_row(existing)

            normalized_payload = self._normalize_payload(initial_payload)
            digest = compute_policy_digest(policy_key, initial_version, normalized_payload)
            now = utc_now_iso()
            serialized = json.dumps(normalized_payload, sort_keys=True, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO firmware_gate_policies (
                    policy_key, version, config_digest, policy_json,
                    updated_by, change_note, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (policy_key, initial_version, digest, serialized, updated_by, change_note, now),
            )
            conn.execute(
                """
                INSERT INTO firmware_gate_history (
                    policy_key, version, config_digest, policy_json,
                    updated_by, change_note, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (policy_key, initial_version, digest, serialized, updated_by, change_note, now),
            )
            row = conn.execute(
                "SELECT * FROM firmware_gate_policies WHERE policy_key = ?",
                (policy_key,),
            ).fetchone()
            return _snapshot_from_row(row)

    def fetch_active(self, policy_key: str) -> FirmwareGateSnapshot | None:
        with self._db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM firmware_gate_policies WHERE policy_key = ?",
                (policy_key,),
            ).fetchone()
            return None if row is None else _snapshot_from_row(row)

    def fetch_history(self, policy_key: str) -> list[dict[str, Any]]:
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT version, config_digest, updated_by, change_note, committed_at
                FROM firmware_gate_history
                WHERE policy_key = ?
                ORDER BY version ASC
                """,
                (policy_key,),
            ).fetchall()
            return [dict(r) for r in rows]

    def commit_optimistic_update(
        self,
        request: FirmwareGateUpdateRequest,
    ) -> FirmwareGateSnapshot:
        """Atomically bump policy version via SQL WHERE version = expected_version CAS."""
        with self._db.write_transaction() as conn:
            current_row = conn.execute(
                "SELECT * FROM firmware_gate_policies WHERE policy_key = ?",
                (request.policy_key,),
            ).fetchone()
            if current_row is None:
                raise KeyError(f"Unknown firmware gate policy '{request.policy_key}'")

            actual_version = int(current_row["version"])
            if actual_version != request.expected_version:
                raise FirmwareGateVersionConflictError(
                    policy_key=request.policy_key,
                    expected_version=request.expected_version,
                    actual_version=actual_version,
                )

            payload = json.loads(str(current_row["policy_json"]))
            banned_set = set(payload.get("banned_mod_skus") or ())
            for sku in request.add_banned_skus:
                if str(sku).strip():
                    banned_set.add(str(sku).strip())
            for sku in request.remove_banned_skus:
                banned_set.discard(str(sku).strip())
            payload["banned_mod_skus"] = sorted(banned_set)

            fw_rules = dict(payload.get("airframe_firmware_rules") or {})
            for model, rule_patch in request.firmware_rule_overrides.items():
                existing_rule = dict(fw_rules.get(model) or {})
                existing_rule.update(rule_patch)
                fw_rules[model] = existing_rule
            payload["airframe_firmware_rules"] = fw_rules

            if request.add_airspace_rules:
                by_id = {
                    str(r["rule_id"]): dict(r)
                    for r in (payload.get("airspace_ban_rules") or ())
                }
                for new_rule in request.add_airspace_rules:
                    by_id[str(new_rule["rule_id"])] = dict(new_rule)
                payload["airspace_ban_rules"] = [by_id[k] for k in sorted(by_id)]

            if request.channel_weight_overrides:
                weights = dict(payload.get("channel_weights") or {})
                for ch, w in request.channel_weight_overrides.items():
                    weights[str(ch)] = float(w)
                payload["channel_weights"] = weights

            next_version = actual_version + 1
            normalized_payload = self._normalize_payload(payload)
            next_digest = compute_policy_digest(
                request.policy_key,
                next_version,
                normalized_payload,
            )
            now = utc_now_iso()
            serialized = json.dumps(normalized_payload, sort_keys=True, ensure_ascii=False)

            cursor = conn.execute(
                """
                UPDATE firmware_gate_policies
                SET version = ?, config_digest = ?, policy_json = ?,
                    updated_by = ?, change_note = ?, updated_at = ?
                WHERE policy_key = ? AND version = ?
                """,
                (
                    next_version,
                    next_digest,
                    serialized,
                    request.updated_by,
                    request.change_note,
                    now,
                    request.policy_key,
                    request.expected_version,
                ),
            )
            if cursor.rowcount != 1:
                latest_row = conn.execute(
                    "SELECT version FROM firmware_gate_policies WHERE policy_key = ?",
                    (request.policy_key,),
                ).fetchone()
                latest_ver = int(latest_row["version"]) if latest_row else -1
                raise FirmwareGateVersionConflictError(
                    policy_key=request.policy_key,
                    expected_version=request.expected_version,
                    actual_version=latest_ver,
                )

            conn.execute(
                """
                INSERT INTO firmware_gate_history (
                    policy_key, version, config_digest, policy_json,
                    updated_by, change_note, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request.policy_key,
                    next_version,
                    next_digest,
                    serialized,
                    request.updated_by,
                    request.change_note,
                    now,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM firmware_gate_policies WHERE policy_key = ?",
                (request.policy_key,),
            ).fetchone()
            return _snapshot_from_row(updated_row)

    @staticmethod
    def _normalize_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
        merger_cfg = raw.get("merger") if isinstance(raw.get("merger"), Mapping) else {}
        weights = raw.get("channel_weights") or (merger_cfg.get("channel_weights") if merger_cfg else None) or {
            "airframe_bm25": 0.52,
            "compat_vector": 0.48,
        }
        return {
            "airframe_firmware_rules": dict(sorted((raw.get("airframe_firmware_rules") or {}).items())),
            "banned_mod_skus": sorted(set(str(s).strip() for s in (raw.get("banned_mod_skus") or ()))),
            "airspace_ban_rules": list(raw.get("airspace_ban_rules") or ()),
            "channel_weights": {str(k): float(v) for k, v in sorted(weights.items())},
        }
