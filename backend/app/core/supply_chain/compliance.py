from __future__ import annotations

import os

import yaml


def get_effective_rules(part_id: int, settings_path: str) -> dict:
    """Resolve the compliance rules that apply to one part.

    Args:
        part_id: Part identifier.
        settings_path: Path to ``settings.yaml``.

    Returns:
        The global rules merged with the part-specific overrides. When
        ``strict_override`` is true, only the global rules are returned.
        Returns an empty dict when the file is missing, empty, or unreadable.
    """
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


def is_compliant(row: dict, settings_path: str) -> bool:
    """Check one supplier row against the effective compliance rules.

    Args:
        row: Supplier row (Series or dict) with ``part_id``, ``country_risk``,
            ``reliability``, ``co2_per_unit`` and ``norm_system``.
        settings_path: Path to ``settings.yaml``.

    Returns:
        True if the row passes every rule or no rules are configured. False if
        a rule is violated, a required column is missing, or the check fails.
    """
    try:
        part_id = row["part_id"]
        rules = get_effective_rules(part_id, settings_path)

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
    # Ranking calls this per row; one malformed row must exclude that supplier, not abort the request.
    except Exception as exc:
        print(f"DEBUG: Fehler bei Compliance-Check: {exc}")
        return False
