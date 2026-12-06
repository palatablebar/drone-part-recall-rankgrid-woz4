"""Deterministic airspace rule priority arbiter and half-open effective-window evaluator."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from drone_part_recall.airspace_mod_blocker.contracts import (
    AirspaceBlockDecision,
    PartComplianceMeta,
)
from drone_part_recall.core.drone_wal_db import (
    ensure_utc_datetime,
    parse_firmware_tuple,
)
from drone_part_recall.firmware_gate_cache.contracts import (
    AirframeFirmwareRule,
    AirspaceRuleRecord,
)

ACTION_PRECEDENCE: dict[str, int] = {
    "DENY": 0,
    "WARN": 1,
    "ALLOW": 2,
}


def is_rule_active_at(rule: AirspaceRuleRecord, query_time: datetime | str) -> bool:
    """Enforce half-open effective window [effective_from, effective_until) in UTC."""
    query_utc = ensure_utc_datetime(query_time)
    start_utc = ensure_utc_datetime(rule.effective_from)
    if query_utc < start_utc:
        return False
    if rule.effective_until is not None:
        end_utc = ensure_utc_datetime(rule.effective_until)
        if query_utc >= end_utc:
            return False
    return True


def _rule_matches_scope(
    rule: AirspaceRuleRecord,
    airframe_model: str,
    airspace_zone: str,
    mod_tags: Sequence[str],
) -> tuple[bool, int]:
    zone_norm = airspace_zone.strip().upper()
    rule_zone = rule.airspace_zone.strip().upper()
    if rule_zone != "*" and rule_zone != zone_norm:
        return False, 0

    model_norm = airframe_model.strip().lower()
    rule_models = [m.strip().lower() for m in rule.airframe_models]
    if "*" not in rule_models and model_norm not in rule_models:
        return False, 0

    part_tag_set = {t.strip().lower() for t in mod_tags if t.strip()}
    rule_tag_set = {t.strip().lower() for t in rule.mod_tags if t.strip()}
    if rule_tag_set and not (part_tag_set & rule_tag_set):
        return False, 0

    specificity = 0
    if rule_zone != "*":
        specificity += 2
    if "*" not in rule_models:
        specificity += 2
    if rule_tag_set:
        specificity += len(part_tag_set & rule_tag_set)
    return True, specificity


def arbitrate_airspace_rules(
    rules: Sequence[AirspaceRuleRecord],
    airframe_model: str,
    airspace_zone: str,
    mod_tags: Sequence[str],
    query_time: datetime | str,
) -> AirspaceBlockDecision:
    """Arbitrate overlapping airspace rules by priority then DENY > WARN > ALLOW."""
    query_utc = ensure_utc_datetime(query_time)
    active_matches: list[tuple[tuple[int, int, int, str], AirspaceRuleRecord]] = []
    expired_or_future: list[str] = []

    for rule in rules:
        scoped, specificity = _rule_matches_scope(
            rule=rule,
            airframe_model=airframe_model,
            airspace_zone=airspace_zone,
            mod_tags=mod_tags,
        )
        if not scoped:
            continue
        if not is_rule_active_at(rule, query_utc):
            expired_or_future.append(rule.rule_id)
            continue
        action_rank = ACTION_PRECEDENCE.get(rule.action.upper(), 0)
        sort_key = (-rule.priority, action_rank, -specificity, rule.rule_id)
        active_matches.append((sort_key, rule))

    if not active_matches:
        return AirspaceBlockDecision(
            action="ALLOW",
            winning_rule_id="DEFAULT-ALLOW",
            winning_priority=0,
            reason="No active airspace restriction matched this spare part",
            matched_rule_ids=(),
            expired_rule_ids=tuple(sorted(expired_or_future)),
        )

    active_matches.sort(key=lambda item: item[0])
    winner = active_matches[0][1]
    return AirspaceBlockDecision(
        action=winner.action.upper(),
        winning_rule_id=winner.rule_id,
        winning_priority=winner.priority,
        reason=winner.reason,
        matched_rule_ids=tuple(r.rule_id for _, r in active_matches),
        expired_rule_ids=tuple(sorted(expired_or_future)),
    )


def check_firmware_and_airframe_compat(
    part_meta: PartComplianceMeta,
    airframe_model: str,
    firmware_version: str,
    policy_fw_rule: AirframeFirmwareRule | None,
) -> tuple[bool, str, str]:
    """Validate airframe model membership, part firmware bounds, and policy firmware gate."""
    model_norm = airframe_model.strip().lower()
    supported_models = {m.strip().lower() for m in part_meta.airframe_models}
    if supported_models and model_norm not in supported_models:
        return (
            False,
            "airframe_mismatch",
            f"Part {part_meta.sku} supports {sorted(part_meta.airframe_models)}, incompatible with {airframe_model}",
        )

    fw_tuple = parse_firmware_tuple(firmware_version)
    part_min = parse_firmware_tuple(part_meta.min_firmware)
    part_max = parse_firmware_tuple(part_meta.max_firmware)
    if fw_tuple < part_min or fw_tuple > part_max:
        return (
            False,
            "firmware_incompatible",
            f"Airframe firmware {firmware_version} outside part {part_meta.sku} window [{part_meta.min_firmware}, {part_meta.max_firmware}]",
        )

    if policy_fw_rule is not None:
        gate_min = parse_firmware_tuple(policy_fw_rule.min_firmware)
        gate_max = parse_firmware_tuple(policy_fw_rule.max_firmware)
        if fw_tuple < gate_min or fw_tuple > gate_max:
            return (
                False,
                "policy_firmware_gate",
                f"Airframe firmware {firmware_version} rejected by policy gate [{policy_fw_rule.min_firmware}, {policy_fw_rule.max_firmware}]",
            )
        if policy_fw_rule.allowed_bus_voltages_v:
            within_bus = any(
                abs(part_meta.rated_voltage_v - allowed_v) <= 1.0
                for allowed_v in policy_fw_rule.allowed_bus_voltages_v
            )
            if not within_bus:
                return (
                    False,
                    "voltage_gate_mismatch",
                    f"Part bus voltage {part_meta.rated_voltage_v}V incompatible with {airframe_model} allowed {list(policy_fw_rule.allowed_bus_voltages_v)}V",
                )

    return True, "ok", "Firmware and airframe checks passed"
