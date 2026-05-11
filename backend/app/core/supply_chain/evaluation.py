"""Judge risk + calculator KPIs for a supplier chain; greedy coordinate-wise optimizer."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from app.core.supply_chain import costing


def evaluate_bundle(
    suppliers_list: list,
    order_quantity,
    settings_path: str,
    judge_model,
    judge_features: list[str],
    calculate_effective_costs_for_df: Callable[..., float],
    calculate_judge_features_fn: Callable[..., dict],
) -> dict:
    if not suppliers_list:
        return {}

    df = pd.DataFrame(suppliers_list)

    total_effective_cost = 0.0
    raw_price_sum = 0.0
    total_co2 = 0.0
    weighted_qty_sum = 0

    for _, row in df.iterrows():
        p_id = row.get("part_id")
        p_qty = order_quantity if order_quantity is not None else costing.get_quantity_for_part(p_id, settings_path)

        row_df = pd.DataFrame([row])
        eff_cost = calculate_effective_costs_for_df(row_df, p_qty)

        total_effective_cost += eff_cost
        raw_price_sum += row["price"] * p_qty
        total_co2 += row.get("co2_per_unit", 0) * p_qty
        weighted_qty_sum += p_qty

    feats = calculate_judge_features_fn(df, order_quantity)

    feats["total_cost_norm"] = 0.5  # blended with direct_impact; kept for stable judge UX

    if judge_model:
        feat_df = pd.DataFrame([feats])[judge_features]
        base_risk = judge_model.predict_proba(feat_df)[0][1]
    else:
        base_risk = 0.5

    direct_impact = (
        feats.get("max_country_risk", 0) * 0.50
        + (1 - feats.get("avg_reliability", 1)) * 0.35
        + (1 - feats.get("tech_diversity", 1)) * 0.15
    )

    final_risk_score = max(0, min(1.0, base_risk * 0.6 + direct_impact * 0.4))

    savings = raw_price_sum - total_effective_cost
    savings_pct = (savings / raw_price_sum * 100) if raw_price_sum > 0 else 0

    return {
        "calculator": {
            "total_cost": round(total_effective_cost, 2),
            "savings": round(savings, 2),
            "savings_percent": round(savings_pct, 2),
            "total_co2": round(total_co2, 2),
            "max_lead_time": int(df["lead_time_days"].max()),
        },
        "judge": {
            "risk_score": round(float(final_risk_score), 3),
            "status": "Critical"
            if final_risk_score > 0.65
            else ("Warning" if final_risk_score > 0.3 else "Stable"),
        },
        "features": feats,
        "meta": {
            "applied_mixed_quantities": order_quantity is None,
            "total_units": weighted_qty_sum,
        },
    }


def optimize_candidates(
    candidates_map: dict,
    order_quantity,
    evaluate_fn: Callable[..., dict],
) -> dict:
    part_ids = sorted(int(k) for k in candidates_map.keys())

    current_best_chain = {p_id: candidates_map[p_id][0] for p_id in part_ids}

    def get_eval(chain_dict):
        ordered_list = [chain_dict[p] for p in part_ids]
        return evaluate_fn(ordered_list, order_quantity)

    current_eval = get_eval(current_best_chain)
    current_risk = current_eval["judge"]["risk_score"]

    logs = [f"Optimierung gestartet. Initiales Risiko: {round(current_risk, 3)}"]

    for p_id in part_ids:
        scout_options = candidates_map[p_id]
        best_found_for_this_part = current_best_chain[p_id]

        for option in scout_options:
            test_chain = current_best_chain.copy()
            test_chain[p_id] = option

            temp_eval = get_eval(test_chain)
            temp_risk = temp_eval["judge"]["risk_score"]

            if temp_risk < current_risk:
                current_risk = temp_risk
                best_found_for_this_part = option
                logs.append(
                    f"Part {p_id}: Risiko gesenkt auf {round(current_risk, 3)} durch {option['supplier_name']}"
                )

            elif temp_risk == current_risk:
                if temp_eval["calculator"]["total_cost"] < current_eval["calculator"]["total_cost"]:
                    best_found_for_this_part = option

        current_best_chain[p_id] = best_found_for_this_part
        current_eval = get_eval(current_best_chain)

    final_selection = [current_best_chain[p] for p in part_ids]
    final_eval = evaluate_fn(final_selection, order_quantity)

    final_eval["recommended_selection"] = final_selection
    final_eval["optimization_logs"] = logs

    return final_eval
