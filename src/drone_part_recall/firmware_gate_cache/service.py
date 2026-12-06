"""Service facade for M6 firmware gate persistence, CAS updates, and digest invalidation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from drone_part_recall.core.drone_wal_db import DroneWalDatabase
from drone_part_recall.firmware_gate_cache.contracts import (
    FirmwareGateSnapshot,
    FirmwareGateUpdateRequest,
)
from drone_part_recall.firmware_gate_cache.gate_repository import FirmwareGateRepository

InvalidationListener = Callable[[FirmwareGateSnapshot], None]


class FirmwareGateCacheService:
    """Manages active firmware compatibility gates and notifies downstream caches on version bumps."""

    def __init__(
        self,
        database: DroneWalDatabase,
        policy_key: str = "ag-drone-compat-default",
    ) -> None:
        self._db = database
        self._repo = FirmwareGateRepository(database)
        self._policy_key = policy_key
        self._cached_snapshot: FirmwareGateSnapshot | None = None
        self._listeners: list[InvalidationListener] = []

    @property
    def policy_key(self) -> str:
        return self._policy_key

    def register_invalidation_listener(self, listener: InvalidationListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def bootstrap_from_file(self, policy_path: str | Path) -> FirmwareGateSnapshot:
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        return self.bootstrap_from_dict(raw)

    def bootstrap_from_dict(self, raw: Mapping[str, Any]) -> FirmwareGateSnapshot:
        policy_key = str(raw.get("policy_key") or self._policy_key).strip()
        self._policy_key = policy_key
        initial_version = int(raw.get("initial_version", 1))
        snapshot = self._repo.seed_if_absent(
            policy_key=policy_key,
            initial_payload=raw,
            initial_version=initial_version,
        )
        self._cached_snapshot = snapshot
        return snapshot

    def get_active_snapshot(self, refresh: bool = True) -> FirmwareGateSnapshot:
        if not refresh and self._cached_snapshot is not None:
            return self._cached_snapshot
        snapshot = self._repo.fetch_active(self._policy_key)
        if snapshot is None:
            raise LookupError(f"Firmware gate policy '{self._policy_key}' has not been initialized")
        previous = self._cached_snapshot
        self._cached_snapshot = snapshot
        if previous is not None and (
            previous.version != snapshot.version
            or previous.config_digest != snapshot.config_digest
        ):
            self._notify_listeners(snapshot)
        return snapshot

    def update_gate(self, request: FirmwareGateUpdateRequest) -> FirmwareGateSnapshot:
        """Apply CAS-guarded firmware/banned-mod update and trigger cache invalidation."""
        snapshot = self._repo.commit_optimistic_update(request)
        self._cached_snapshot = snapshot
        self._notify_listeners(snapshot)
        return snapshot

    def is_digest_fresh(self, policy_version: int, config_digest: str) -> bool:
        """Verify whether a downstream cache entry matches current WAL version & digest."""
        active = self.get_active_snapshot(refresh=True)
        return active.version == policy_version and active.config_digest == config_digest

    def list_version_history(self) -> list[dict[str, Any]]:
        return self._repo.fetch_history(self._policy_key)

    def _notify_listeners(self, snapshot: FirmwareGateSnapshot) -> None:
        for listener in self._listeners:
            listener(snapshot)
