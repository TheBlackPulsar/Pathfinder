from __future__ import annotations

import os

import numpy as np
import pandas as pd
import yaml


def get_quantity_for_part(part_id: int, settings_path: str) -> int | float:
    """Return the configured order quantity for one part.

    Args:
        part_id: Part identifier; matched as a string key in the settings file.
        settings_path: Path to ``settings.yaml``.

    Returns:
        The part-specific quantity if set, otherwise ``default_order_quantity``.
        Returns 0 when the file is missing, empty, or cannot be read.
    """
    try:
        if os.path.exists(settings_path):
            with open(settings_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)

                if not data:
                    return 0

                inventory = data.get("inventory_settings", {})
                specific_map = inventory.get("part_specific_quantities", {})

                if str(part_id) in specific_map:
                    return specific_map[str(part_id)]

                return inventory.get("default_order_quantity", 0)

    except OSError as exc:
        print(f"Fehler beim Laden der Menge für Part {part_id}: {exc}")

    return 0


def calculate_effective_costs(df: pd.DataFrame, order_quantity, settings_path: str) -> float:
    """Sum the order cost of all supplier rows after volume discounts.

    Args:
        df: Supplier rows with ``part_id``, ``price``, ``discount_threshold``
            (order quantity in pieces) and ``discount_percent`` (fraction 0-1).
        order_quantity: Quantity applied to every row, or ``None`` to use the
            per-part quantity from the settings file.
        settings_path: Path to ``settings.yaml``.

    Returns:
        Total cost in euros. The discount applies to the whole order once the
        quantity reaches the threshold.
    """
    total = 0.0

    for _, row in df.iterrows():
        part_id = row.get("part_id")
        current_qty = order_quantity if order_quantity is not None else get_quantity_for_part(part_id, settings_path)

        base_price_total = row["price"] * current_qty

        threshold = row.get("discount_threshold", float("inf"))
        rate = row.get("discount_percent", 0.0)

        if current_qty >= threshold:
            effective_price = base_price_total * (1 - rate)
        else:
            effective_price = base_price_total

        total += effective_price

    return float(total)


def clip_cost_norm(total_mix_cost: float, total_units: float, avg_price_benchmark: float = 500.0) -> float:
    """Normalize the average unit cost of a chain to the range 0-1.

    Args:
        total_mix_cost: Total effective cost of the chain in euros.
        total_units: Total number of ordered units.
        avg_price_benchmark: Unit price that maps to 1.0.

    Returns:
        Average unit cost divided by the benchmark, clipped to 0-1. Returns the
        neutral value 0.5 when no units are ordered.
    """
    if total_units > 0:
        cost_norm = np.clip((total_mix_cost / total_units) / avg_price_benchmark, 0, 1)
    else:
        cost_norm = 0.5
    return float(np.clip(cost_norm, 0, 1))
