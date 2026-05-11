"""tech_stack_score + compliance flag; bundle-level aggregates for the judge."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from app.core.supply_chain.constants import TECH_STACK_SCORE_MAP
from app.core.supply_chain import costing


def prepare_scout_features(df: pd.DataFrame, is_compliant_fn: Callable[..., bool]) -> pd.DataFrame:
    df_ready = df.copy()

    if "tech_stack_score" not in df_ready.columns:
        if "tech_stack" in df_ready.columns:
            df_ready["tech_stack_score"] = df_ready["tech_stack"].map(TECH_STACK_SCORE_MAP).fillna(0.5)
        else:
            df_ready["tech_stack_score"] = 0.5

    df_ready["is_compliant_int"] = df_ready.apply(lambda row: 1.0 if is_compliant_fn(row) else 0.0, axis=1)

    return df_ready


def calculate_judge_features(
    df: pd.DataFrame,
    order_quantity,
    settings_path: str,
    is_compliant_fn: Callable[..., bool],
) -> dict:
    df_tech = prepare_scout_features(df, is_compliant_fn)
    avg_tech = float(df_tech["tech_stack_score"].mean())

    unique_stacks = df["tech_stack"].nunique()
    tech_resilience = 1.0 if unique_stacks <= 2 else (0.7 if unique_stacks == 3 else 0.3)  # fewer stacks → higher score

    total_mix_cost = 0.0
    total_units = 0
    for _, row in df.iterrows():
        p_id = row.get("part_id")
        q = order_quantity if order_quantity is not None else costing.get_quantity_for_part(p_id, settings_path)
        total_mix_cost += costing.calculate_effective_costs(pd.DataFrame([row]), q, settings_path)
        total_units += q

    cost_norm = costing.clip_cost_norm(total_mix_cost, total_units)
    avg_co2 = np.clip(df["co2_per_unit"].mean() / 40.0, 0, 1)

    features = {
        "tech_diversity": tech_resilience,
        "avg_tech_level": avg_tech,
        "norm_mismatch": float(1.0 if df["norm_system"].nunique() > 1 else 0.0),
        "max_country_risk": float(df["country_risk"].max()),
        "avg_reliability": float(df["reliability"].mean()),
        "total_cost_norm": np.clip(cost_norm, 0, 1),
        "avg_co2_impact": float(avg_co2),
    }

    features["risk_reliability_ratio"] = features["max_country_risk"] / (features["avg_reliability"] + 1e-6)
    features["cost_co2_interaction"] = features["total_cost_norm"] * features["avg_co2_impact"]

    return features
