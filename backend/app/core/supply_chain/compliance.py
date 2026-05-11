"""Part-scoped compliance from settings.yaml (global + optional part_specific merge)."""

from __future__ import annotations

import os

import yaml


def get_effective_rules(part_id: int, settings_path: str) -> dict:
    try:
        if not os.path.exists(settings_path):
            return {}

        with open(settings_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)

        if not data:
            return {}

        rules = data.get("compliance_rules", {})
        global_rules = rules.get("global", {}).copy()
        part_specific = rules.get("part_specific", {}).get(str(part_id), {}).copy()
        strict_override = global_rules.get("strict_override", False)

        if strict_override:
            return global_rules

        effective = global_rules.copy()
        effective.update(part_specific)
        return effective

    except OSError as exc:
        print(f"Fehler beim Laden der Regeln für Part {part_id}: {exc}")
        return {}


def is_compliant(row, settings_path: str) -> bool:
    try:
        p_id = row["part_id"]
        rules = get_effective_rules(p_id, settings_path)

        if not rules:
            return True

        if float(row["country_risk"]) > rules.get("max_country_risk", 1.0):
            return False
        if float(row["reliability"]) < rules.get("min_reliability", 0):
            return False
        if float(row["co2_per_unit"]) > rules.get("max_co2", 999999.0):
            return False

        required_norms = rules.get("required_norms", [])
        if required_norms and row["norm_system"] not in required_norms:
            return False

        return True

    except KeyError as exc:
        print(f"DEBUG: Spalte {exc} fehlt in {type(row)}")
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"DEBUG: Fehler bei Compliance-Check: {exc}")
        return False
