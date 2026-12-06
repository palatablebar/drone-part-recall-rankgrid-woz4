"""Public data contracts for firmware compatibility gating and banned-mod versioning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class FirmwareGateVersionConflictError(RuntimeError):
    """Raised when an optimistic-lock policy update targets a stale version."""

    def __init__(self, policy_key: str, expected_version: int, actual_version: int) -> None:
        self.policy_key = policy_key
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Firmware gate optimistic lock conflict on '{policy_key}': "
            f"expected version {expected_version}, actual version {actual_version}"
        )


@dataclass(frozen=True)
class AirframeFirmwareRule:
    airframe_model: str
    min_firmware: str
    max_firmware: str
    allowed_bus_voltages_v: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "airframe_model": self.airframe_model,
            "min_firmware": self.min_firmware,
            "max_firmware": self.max_firmware,
            "allowed_bus_voltages_v": list(self.allowed_bus_voltages_v),
        }

    @classmethod
    def from_dict(cls, model: str, raw: Mapping[str, Any]) -> "AirframeFirmwareRule":
        volts = tuple(sorted(float(v) for v in (raw.get("allowed_bus_voltages_v") or ())))
        return cls(
            airframe_model=str(model).strip(),
            min_firmware=str(raw.get("min_firmware", "00.00.0000")).strip(),
            max_firmware=str(raw.get("max_firmware", "99.99.9999")).strip(),
            allowed_bus_voltages_v=volts,
        )


@dataclass(frozen=True)
class AirspaceRuleRecord:
    rule_id: str
    priority: int
    action: str
    airspace_zone: str
    airframe_models: tuple[str, ...]
    mod_tags: tuple[str, ...]
    effective_from: str
    effective_until: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "priority": self.priority,
            "action": self.action,
            "airspace_zone": self.airspace_zone,
            "airframe_models": list(self.airframe_models),
            "mod_tags": list(self.mod_tags),
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AirspaceRuleRecord":
        return cls(
            rule_id=str(raw["rule_id"]).strip(),
            priority=int(raw["priority"]),
            action=str(raw["action"]).strip().upper(),
            airspace_zone=str(raw.get("airspace_zone", "*")).strip(),
            airframe_models=tuple(str(m).strip() for m in (raw.get("airframe_models") or ("*",))),
            mod_tags=tuple(str(t).strip() for t in (raw.get("mod_tags") or ())),
            effective_from=str(raw["effective_from"]).strip(),
            effective_until=(
                None if raw.get("effective_until") in (None, "") else str(raw["effective_until"]).strip()
            ),
            reason=str(raw.get("reason", "")).strip(),
        )


@dataclass(frozen=True)
class FirmwareGateSnapshot:
    policy_key: str
    version: int
    config_digest: str
    airframe_firmware_rules: dict[str, AirframeFirmwareRule]
    banned_mod_skus: tuple[str, ...]
    airspace_ban_rules: tuple[AirspaceRuleRecord, ...]
    channel_weights: dict[str, float] = field(default_factory=dict)
    updated_by: str = "system"
    change_note: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_key": self.policy_key,
            "version": self.version,
            "config_digest": self.config_digest,
            "airframe_firmware_rules": {
                k: v.to_dict() for k, v in sorted(self.airframe_firmware_rules.items())
            },
            "banned_mod_skus": list(self.banned_mod_skus),
            "airspace_ban_rules": [r.to_dict() for r in self.airspace_ban_rules],
            "channel_weights": dict(sorted(self.channel_weights.items())),
            "updated_by": self.updated_by,
            "change_note": self.change_note,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class FirmwareGateUpdateRequest:
    policy_key: str
    expected_version: int
    updated_by: str
    change_note: str
    add_banned_skus: tuple[str, ...] = ()
    remove_banned_skus: tuple[str, ...] = ()
    firmware_rule_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    add_airspace_rules: tuple[dict[str, Any], ...] = ()
    channel_weight_overrides: dict[str, float] = field(default_factory=dict)
