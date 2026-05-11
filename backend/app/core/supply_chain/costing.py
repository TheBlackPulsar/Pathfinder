"""Order qty from settings; row-level price × qty with optional volume discount."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import yaml


def get_quantity_for_part(part_id, settings_path: str) -> int | float:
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
    total = 0.0

    for _, row in df.iterrows():
        p_id = row.get("part_id")
        current_qty = order_quantity if order_quantity is not None else get_quantity_for_part(p_id, settings_path)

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
    if total_units > 0:
        cost_norm = np.clip((total_mix_cost / total_units) / avg_price_benchmark, 0, 1)
    else:
        cost_norm = 0.5
    return float(np.clip(cost_norm, 0, 1))
