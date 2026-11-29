from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from app.core.supply_chain import costing
from app.core.supply_chain.runtime_cache import model_generation, remember_copy, settings_mtime
from app.core.supply_chain.types import EvaluationResult, OrderQuantityPieces, SupplierRow


_FINGERPRINT_FIELDS = (
    "part_id",
    "supplier_name",
    "price",
    "reliability",
    "lead_time_days",
    "country_risk",
    "co2_per_unit",
    "discount_threshold",
    "discount_percent",
    "tech_stack",
    "norm_system",
)


def _fingerprint_value(value: Any) -> int | float | str | bool | None:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = round(float(value), 6)
        # JSON turns 10.0 into 10, so whole numbers share one key with the server rows.
        if number.is_integer():
            return int(number)
        return number
    return str(value)


def _candidate_fingerprint(candidates_map: dict) -> tuple:
    # Names can repeat across generated rows, so the key includes the scored fields.
    parts = []
    for part_id in sorted(int(key) for key in candidates_map):
        rows = tuple(
            tuple(_fingerprint_value(row.get(field)) for field in _FINGERPRINT_FIELDS)
            for row in candidates_map[part_id]
            if isinstance(row, dict)
        )
        parts.append((part_id, rows))
    return tuple(parts)


def evaluate_bundle(
    suppliers_list: list[SupplierRow],
    order_quantity: OrderQuantityPieces,
    settings_path: str,
    judge_model,
    judge_features: list[str],
    calculate_effective_costs_for_df: Callable[..., float],
    calculate_judge_features_fn: Callable[..., dict],
) -> EvaluationResult:
    """Compute cost, CO2 and judge risk for one complete supplier chain.

    Args:
        suppliers_list: Supplier rows, one per part.
        order_quantity: Quantity for every part, or ``None`` to use the per-part
            quantities from the settings file.
        settings_path: Path to ``settings.yaml``.
        judge_model: Fitted judge classifier, or ``None`` to use a neutral 0.5.
        judge_features: Column order expected by the judge.
        calculate_effective_costs_for_df: ``fn(df, quantity)`` returning euros.
        calculate_judge_features_fn: ``fn(df, quantity)`` returning chain features.

    Returns:
        A dict with ``calculator`` (cost in euros, savings, CO2 in kg, max lead
        time in days), ``judge`` (risk 0-1 rounded and exact, its two parts, and
        a status of Stable, Warning or Critical), ``features`` and ``meta``.
        Returns an empty dict for an empty chain.
    """
    if not suppliers_list:
        return {}

    df = pd.DataFrame(suppliers_list)

    total_effective_cost = 0.0
    raw_price_sum = 0.0
    total_co2 = 0.0
    weighted_qty_sum = 0

    for _, row in df.iterrows():
        part_id = row.get("part_id")
        p_qty = order_quantity if order_quantity is not None else costing.get_quantity_for_part(part_id, settings_path)

        row_df = pd.DataFrame([row])
        eff_cost = calculate_effective_costs_for_df(row_df, p_qty)

        total_effective_cost += eff_cost
        raw_price_sum += row["price"] * p_qty
        total_co2 += row.get("co2_per_unit", 0) * p_qty
        weighted_qty_sum += p_qty

    feats = calculate_judge_features_fn(df, order_quantity)

    # Cost is held neutral so the judge rates stability only; price stays a separate
    # tie-breaker in optimize_candidates instead of shifting the risk score.
    feats["total_cost_norm"] = 0.5

    if judge_model:
        feat_df = pd.DataFrame([feats])[judge_features]
        base_risk = judge_model.predict_proba(feat_df)[0][1]
    else:
        base_risk = 0.5

    # The direct formula anchors the score to readable facts even where the learned judge is
    # overconfident. guide_format._displayed_risk must use the same weights.
    direct_impact = (
        feats.get("max_country_risk", 0) * 0.50
        + (1 - feats.get("avg_reliability", 1)) * 0.35
        + (1 - feats.get("tech_diversity", 1)) * 0.15
    )

    final_risk_score = max(0.0, min(1.0, base_risk * 0.6 + direct_impact * 0.4))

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
            "risk_score_exact": float(final_risk_score),
            "model_risk": float(base_risk),
            "direct_impact": float(direct_impact),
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


def _exact_risk(evaluation: EvaluationResult) -> float:
    judge = evaluation.get("judge") or {}
    if judge.get("risk_score_exact") is not None:
        return float(judge["risk_score_exact"])
    return float(judge.get("risk_score") or 0.0)


def optimize_candidates(
    candidates_map: dict[int, list[SupplierRow]],
    order_quantity: OrderQuantityPieces,
    evaluate_fn: Callable[..., EvaluationResult],
) -> EvaluationResult:
    """Pick one supplier per part that minimizes the judge risk of the chain.

    Starts from the first candidate of every part and swaps one part at a time
    whenever the swap lowers the risk. Passes repeat until no swap helps, so an
    earlier part is re-checked after a later part changed. Cost only decides
        between options whose risk is equal within 1e-4. A later call with the
        same shortlist reuses this search instead of walking the swaps again.

    Args:
        candidates_map: Candidate supplier rows keyed by part id, best scout
            score first. Every list must be non-empty.
        order_quantity: Passed through to ``evaluate_fn``.
        evaluate_fn: ``fn(suppliers, quantity)`` returning an ``evaluate_bundle`` result.

    Returns:
        The evaluation of the final chain plus ``recommended_selection`` (one row
        per part, sorted by part id) and ``optimization_logs``.
    """
    cache_key = (
        "optimize",
        model_generation(),
        settings_mtime(),
        None if order_quantity is None else _fingerprint_value(order_quantity),
        _candidate_fingerprint(candidates_map),
    )
    return remember_copy(
        cache_key,
        lambda: _search_candidates(candidates_map, order_quantity, evaluate_fn),
    )


def _search_candidates(
    candidates_map: dict[int, list[SupplierRow]],
    order_quantity: OrderQuantityPieces,
    evaluate_fn: Callable[..., EvaluationResult],
) -> EvaluationResult:
    part_ids = sorted(int(k) for k in candidates_map.keys())

    current_best_chain = {part_id: candidates_map[part_id][0] for part_id in part_ids}

    def get_eval(chain_dict):
        ordered_list = [chain_dict[p] for p in part_ids]
        return evaluate_fn(ordered_list, order_quantity)

    current_eval = get_eval(current_best_chain)
    current_risk = _exact_risk(current_eval)

    logs = [f"Optimierung gestartet. Initiales Risiko: {round(current_risk, 3)}"]
    seen = set()

    for _pass in range(max(len(part_ids), 1)):
        # A repeated chain means the swaps cycle; stop instead of looping forever.
        signature = tuple(current_best_chain[part_id].get("supplier_name") for part_id in part_ids)
        if signature in seen:
            break
        seen.add(signature)
        changed = False

        for part_id in part_ids:
            best_found_for_this_part = current_best_chain[part_id]
            best_risk = current_risk
            best_cost = current_eval["calculator"]["total_cost"]

            for option in candidates_map[part_id]:
                if option.get("supplier_name") == best_found_for_this_part.get("supplier_name"):
                    continue

                test_chain = current_best_chain.copy()
                test_chain[part_id] = option
                temp_eval = get_eval(test_chain)
                temp_risk = _exact_risk(temp_eval)
                temp_cost = temp_eval["calculator"]["total_cost"]

                # Compare the unrounded risk: rounding to 3 decimals turned real stability
                # differences into ties that the cheaper option then won.
                if temp_risk < best_risk - 1e-4 or (abs(temp_risk - best_risk) <= 1e-4 and temp_cost < best_cost):
                    if temp_risk < best_risk:
                        logs.append(
                            f"Part {part_id}: Risiko gesenkt auf {round(temp_risk, 3)} durch {option['supplier_name']}"
                        )
                    else:
                        logs.append(
                            f"Part {part_id}: gleiche Stabilität, geringere Kosten durch {option['supplier_name']}"
                        )
                    best_found_for_this_part = option
                    best_risk = temp_risk
                    best_cost = temp_cost

            if best_found_for_this_part.get("supplier_name") != current_best_chain[part_id].get("supplier_name"):
                current_best_chain[part_id] = best_found_for_this_part
                current_eval = get_eval(current_best_chain)
                current_risk = _exact_risk(current_eval)
                changed = True

        if not changed:
            break

    final_selection = [current_best_chain[p] for p in part_ids]
    final_eval = evaluate_fn(final_selection, order_quantity)

    final_eval["recommended_selection"] = final_selection
    final_eval["optimization_logs"] = logs

    return final_eval
