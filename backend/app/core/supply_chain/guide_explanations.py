from __future__ import annotations

import os
import threading

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from app.core.supply_chain.constants import JUDGE_FEATURES, SCOUT_FEATURES
from app.core.supply_chain.sklearn_compat import predict_proba as predict_proba_named

_CACHE_LOCK = threading.Lock()
_GLOBAL_CACHE: dict[tuple, dict] = {}
_PREPARED_CACHE: dict[str, tuple] = {"token": None, "frame": None}

SCOUT_META = {
    "price": {"label": "Price", "kind": "money"},
    "reliability": {"label": "Reliability", "kind": "ratio"},
    "lead_time_days": {"label": "Lead time", "kind": "days"},
    "country_risk": {"label": "Country risk", "kind": "ratio"},
    "co2_per_unit": {"label": "CO₂", "kind": "kg"},
    "discount_threshold": {"label": "Discount threshold", "kind": "money"},
    "discount_percent": {"label": "Discount", "kind": "ratio"},
    "tech_stack_score": {"label": "Technology level", "kind": "ratio"},
}

JUDGE_META = {
    "tech_diversity": {"label": "Similar technology", "kind": "ratio"},
    "norm_mismatch": {"label": "Mixed norms", "kind": "flag"},
    "max_country_risk": {"label": "Highest country risk", "kind": "ratio"},
    "avg_reliability": {"label": "Average reliability", "kind": "ratio"},
    "total_cost_norm": {"label": "Overall cost level", "kind": "ratio"},
    "avg_co2_impact": {"label": "Average CO₂", "kind": "ratio"},
    "avg_tech_level": {"label": "Average technology level", "kind": "ratio"},
    "risk_reliability_ratio": {"label": "Risk compared with reliability", "kind": "number"},
    "cost_co2_interaction": {"label": "Cost together with CO₂", "kind": "ratio"},
}

PART_COMPARE_KEYS = [
    "price",
    "reliability",
    "lead_time_days",
    "country_risk",
    "co2_per_unit",
    "discount_percent",
]

CHAIN_COMPARE_KEYS = [
    ("stability", "Stability", "points"),
    ("total_cost", "Cost", "money"),
    ("total_co2", "CO₂", "kg"),
    ("max_lead_time", "Longest lead time", "days"),
    ("max_country_risk", "Highest country risk", "ratio"),
    ("avg_reliability", "Average reliability", "ratio"),
    ("norm_mismatch", "Mixed norms", "flag"),
]


def explain_local(payload: dict, evaluate_fn, prepare_fn, scout_models: dict, scout_features: list[str], data_path: str) -> dict:
    chain = _index_chain(payload.get("chain") or [])
    candidates = _index_candidates(payload.get("candidates") or {})
    if len(chain) < 1:
        return {"error": "Select a supplier for every material on the dashboard first."}

    part_ids = sorted(set(chain) | set(candidates))
    missing = [p for p in part_ids if p not in chain]
    if missing:
        return {"error": "Select a supplier for every material on the dashboard first."}

    current_eval = evaluate_fn([chain[p] for p in part_ids])
    if current_eval.get("error"):
        return {"error": "This chain could not be scored."}

    swaps = _score_swaps(part_ids, chain, candidates, evaluate_fn, current_eval)
    counterfactual = _counterfactual_story(swaps, current_eval)
    reference = _reference_chain(part_ids, candidates, evaluate_fn)
    weak_link = _weak_link_story(chain, reference, part_ids, evaluate_fn, current_eval)

    forces_by_part = {}
    for part_id in part_ids:
        supplier = chain[part_id]
        forces_by_part[str(part_id)] = _local_forces(
            supplier,
            part_id,
            prepare_fn,
            scout_models,
            scout_features,
            data_path,
            candidates.get(part_id) or [],
        )

    focus = counterfactual.get("part_id") or (weak_link.get("highlight_part_id") or part_ids[0])
    status = _chain_lamp(current_eval)
    return {
        "chain_status": status,
        "counterfactual": counterfactual,
        "weak_link": weak_link,
        "forces_by_part": forces_by_part,
        "focus_part_id": int(focus),
    }


def explain_global(scope: str, part_id: int, prepare_fn, judge_features_fn, scout_models: dict, judge_model, scout_features: list[str], judge_features: list[str], data_path: str, is_compliant_fn) -> dict:
    token = _cache_token(data_path)
    key = (token, scope, int(part_id), id(judge_model))
    with _CACHE_LOCK:
        cached = _GLOBAL_CACHE.get(key)
    if cached is not None:
        return cached

    if scope == "chain":
        result = _global_chain(
            prepare_fn,
            judge_features_fn,
            judge_model,
            judge_features,
            data_path,
            is_compliant_fn,
        )
    else:
        result = _global_part(
            int(part_id),
            prepare_fn,
            scout_models,
            scout_features,
            data_path,
        )

    with _CACHE_LOCK:
        _GLOBAL_CACHE[key] = result
    return result


def _cache_token(data_path: str) -> float:
    try:
        return os.path.getmtime(data_path)
    except OSError:
        return 0.0


def _index_chain(chain: list) -> dict[int, dict]:
    indexed = {}
    for row in chain:
        if not isinstance(row, dict) or row.get("part_id") is None:
            continue
        indexed[int(row["part_id"])] = row
    return indexed


def _index_candidates(candidates: dict) -> dict[int, list]:
    indexed = {}
    for key, rows in candidates.items():
        cleaned = [row for row in (rows or []) if isinstance(row, dict)]
        indexed[int(key)] = cleaned
    return indexed


def _stability_points(evaluation: dict) -> float:
    risk = float(evaluation.get("judge", {}).get("risk_score") or 0.0)
    return round((1.0 - risk) * 100.0, 1)


def _chain_lamp(evaluation: dict) -> dict:
    label = evaluation.get("judge", {}).get("status") or "Unknown"
    lamp = {"Stable": "stable", "Warning": "warning", "Critical": "critical"}.get(label, "warning")
    plain = {"Stable": "Stable", "Warning": "Unsteady", "Critical": "Fragile"}.get(label, "Unknown")
    cost = float(evaluation.get("calculator", {}).get("total_cost") or 0.0)
    return {
        "lamp": lamp,
        "label": plain,
        "stability": _stability_points(evaluation),
        "cost_label": _format_kind(cost, "money"),
    }


def _score_swaps(part_ids, chain, candidates, evaluate_fn, current_eval) -> list[dict]:
    current_stability = _stability_points(current_eval)
    current_cost = float(current_eval.get("calculator", {}).get("total_cost") or 0.0)
    swaps = []
    for part_id in part_ids:
        current = chain[part_id]
        current_name = current.get("supplier_name")
        best = None
        for option in candidates.get(part_id, []):
            if option.get("supplier_name") == current_name:
                continue
            trial = dict(chain)
            trial[part_id] = option
            trial_eval = evaluate_fn([trial[p] for p in part_ids])
            if trial_eval.get("error"):
                continue
            stability = _stability_points(trial_eval)
            cost = float(trial_eval.get("calculator", {}).get("total_cost") or 0.0)
            record = {
                "part_id": part_id,
                "part_name": current.get("part_name") or option.get("part_name") or f"Material {part_id}",
                "from_supplier": current,
                "to_supplier": option,
                "from_name": current_name,
                "to_name": option.get("supplier_name"),
                "stability": stability,
                "stability_delta": round(stability - current_stability, 1),
                "cost": cost,
                "cost_delta": round(cost - current_cost, 2),
                "evaluation": trial_eval,
                "current_evaluation": current_eval,
            }
            if best is None or _swap_rank(record) > _swap_rank(best):
                best = record
        if best is not None:
            swaps.append(best)
    return swaps


def _swap_rank(record: dict) -> tuple:
    # Prefer a real stability gain, then a smaller cost increase, then any smaller loss.
    return (record["stability_delta"], -record["cost_delta"])


def _counterfactual_story(swaps: list[dict], current_eval: dict) -> dict:
    if not swaps:
        return {
            "available": False,
            "narrative": "There is no other listed supplier to compare with this chain.",
            "rows": [],
        }

    improving = [s for s in swaps if s["stability_delta"] >= 3]
    chosen = max(improving or swaps, key=_swap_rank)
    improves = chosen["stability_delta"] >= 3
    rows = _delta_rows(chosen)
    narrative = _narrative(chosen, improves)
    return {
        "available": True,
        "improves": improves,
        "part_id": chosen["part_id"],
        "part_name": chosen["part_name"],
        "from_name": chosen["from_name"],
        "to_name": chosen["to_name"],
        "narrative": narrative,
        "stability_delta": chosen["stability_delta"],
        "rows": rows,
        "current_stability": _stability_points(current_eval),
        "alternative_stability": chosen["stability"],
    }


def _narrative(chosen: dict, improves: bool) -> str:
    part = chosen["part_name"]
    origin = chosen["from_name"]
    target = chosen["to_name"]
    consequence = _dependency_clause(chosen)
    old_s = _stability_points(chosen["current_evaluation"])
    new_s = chosen["stability"]
    old_c = _format_kind(float(chosen["current_evaluation"].get("calculator", {}).get("total_cost") or 0), "money")
    new_c = _format_kind(chosen["cost"], "money")
    if abs(new_s - old_s) < 0.05:
        stability_clause = f"Stability stays at {old_s:.1f}%"
    elif new_s > old_s:
        stability_clause = f"Stability rises from {old_s:.1f}% to {new_s:.1f}%"
    else:
        stability_clause = f"Stability falls from {old_s:.1f}% to {new_s:.1f}%"
    outcome = f"{stability_clause}, and cost moves from {old_c} to {new_c}."
    if improves:
        opening = f"Replace the {part} supplier {origin} with {target}."
    else:
        opening = (
            f"No listed supplier raises this chain's stability in a meaningful way. "
            f"The closest change replaces the {part} supplier {origin} with {target}."
        )
    parts = [opening]
    if consequence:
        parts.append(consequence)
    parts.append(outcome)
    return " ".join(parts)


def _dependency_clause(chosen: dict) -> str:
    old = chosen["from_supplier"]
    new = chosen["to_supplier"]
    old_eval = chosen["current_evaluation"]
    new_eval = chosen["evaluation"]
    old_feats = old_eval.get("features") or {}
    new_feats = new_eval.get("features") or {}
    clauses = []

    old_risk = _num(old.get("country_risk"))
    peak = _num(old_feats.get("max_country_risk"))
    new_peak = _num(new_feats.get("max_country_risk"))
    if old_risk is not None and peak is not None and abs(old_risk - peak) <= 0.02 and new_peak is not None and new_peak < peak - 0.01:
        clauses.append("This supplier carried the highest country risk in the chain, so replacing them lowers that peak as well.")

    old_norm = old.get("norm_system")
    new_norm = new.get("norm_system")
    old_mix = _num(old_feats.get("norm_mismatch"))
    new_mix = _num(new_feats.get("norm_mismatch"))
    if old_norm and new_norm and old_norm != new_norm and old_mix is not None and new_mix is not None and old_mix != new_mix:
        if new_mix < old_mix:
            clauses.append("The new supplier uses the same norm as the rest of the chain, so the norm mix disappears.")
        else:
            clauses.append("The new supplier uses a different norm, so the chain no longer shares one norm.")

    if not clauses:
        return ""
    return clauses[0]


def _delta_rows(chosen: dict) -> list[dict]:
    rows = []
    old = chosen["from_supplier"]
    new = chosen["to_supplier"]
    for key in PART_COMPARE_KEYS:
        if key not in old or key not in new:
            continue
        if not _noticeable(key, old.get(key), new.get(key)):
            continue
        meta = SCOUT_META[key]
        rows.append(
            {
                "group": _material_group(chosen),
                "label": meta["label"],
                "current": _format_feature(key, old.get(key), SCOUT_META),
                "alternative": _format_feature(key, new.get(key), SCOUT_META),
                "change": _format_delta(key, old.get(key), new.get(key), SCOUT_META),
                "tone": _part_tone(key, old.get(key), new.get(key)),
                "_mag": abs((_num(new.get(key)) or 0) - (_num(old.get(key)) or 0)),
            }
        )

    old_eval = chosen["current_evaluation"]
    new_eval = chosen["evaluation"]
    current_values = _chain_values(old_eval)
    next_values = _chain_values(new_eval)
    for key, label, kind in CHAIN_COMPARE_KEYS:
        if key not in current_values or key not in next_values:
            continue
        if not _noticeable_kind(kind, current_values[key], next_values[key]):
            continue
        rows.append(
            {
                "group": "Effect on the chain",
                "label": label,
                "current": _format_kind(current_values[key], kind),
                "alternative": _format_kind(next_values[key], kind),
                "change": _format_kind_delta(kind, current_values[key], next_values[key]),
                "tone": _chain_tone(key, current_values[key], next_values[key]),
                "_mag": abs(float(next_values[key]) - float(current_values[key])),
                "_pin": key == "stability",
            }
        )
    kept = []
    for group in (_material_group(chosen), "Effect on the chain"):
        grouped = [row for row in rows if row["group"] == group]
        pinned = [row for row in grouped if row.get("_pin")]
        rest = [row for row in grouped if not row.get("_pin")]
        rest.sort(key=lambda row: row.get("_mag", 0), reverse=True)
        for row in pinned + rest:
            row.pop("_mag", None)
            row.pop("_pin", None)
            kept.append(row)
    return kept


def _material_group(chosen: dict) -> str:
    name = str(chosen.get("part_name") or "Material").strip()
    if not name:
        return "Material"
    return name[:1].upper() + name[1:]


def _chain_values(evaluation: dict) -> dict:
    calc = evaluation.get("calculator") or {}
    feats = evaluation.get("features") or {}
    return {
        "stability": _stability_points(evaluation),
        "total_cost": float(calc.get("total_cost") or 0),
        "total_co2": float(calc.get("total_co2") or 0),
        "max_lead_time": float(calc.get("max_lead_time") or 0),
        "max_country_risk": _num(feats.get("max_country_risk")),
        "avg_reliability": _num(feats.get("avg_reliability")),
        "norm_mismatch": _num(feats.get("norm_mismatch")),
    }


def _part_tone(key: str, current, alternative) -> str:
    delta = (_num(alternative) or 0) - (_num(current) or 0)
    if abs(delta) < 1e-9:
        return "neutral"
    lower_helps = key in {"price", "lead_time_days", "country_risk", "co2_per_unit"}
    helps = delta < 0 if lower_helps else delta > 0
    return "helps" if helps else "hurts"


def _chain_tone(key: str, current, alternative) -> str:
    delta = float(alternative) - float(current)
    if abs(delta) < 1e-9:
        return "neutral"
    higher_helps = key in {"stability", "avg_reliability"}
    helps = delta > 0 if higher_helps else delta < 0
    return "helps" if helps else "hurts"


def _reference_chain(part_ids: list[int], candidates: dict, evaluate_fn) -> dict:
    from app.core.supply_chain.evaluation import optimize_candidates

    shortlist = {part_id: candidates.get(part_id) or [] for part_id in part_ids}
    if any(not shortlist[part_id] for part_id in part_ids):
        return {}
    result = optimize_candidates(shortlist, None, lambda suppliers, _qty: evaluate_fn(suppliers))
    return _index_chain(result.get("recommended_selection") or [])


def _weak_link_story(chain: dict, reference: dict, part_ids: list[int], evaluate_fn, current_eval: dict) -> dict:
    current_stability = _stability_points(current_eval)
    parts = []
    for part_id in part_ids:
        current = chain.get(part_id)
        chosen = reference.get(part_id)
        if current is None or chosen is None:
            continue
        same = current.get("supplier_name") == chosen.get("supplier_name")
        if same:
            points = 0.0
        else:
            trial = dict(chain)
            trial[part_id] = chosen
            trial_eval = evaluate_fn([trial[p] for p in part_ids])
            if trial_eval.get("error"):
                continue
            points = round(_stability_points(trial_eval) - current_stability, 1)
        if same:
            effect = "on"
        elif points > 0.5:
            effect = "short"
        elif points < -0.5:
            effect = "stronger"
        else:
            effect = "barely changes"
        parts.append(
            {
                "part_id": part_id,
                "part_name": current.get("part_name") or chosen.get("part_name") or f"Material {part_id}",
                "supplier_name": current.get("supplier_name"),
                "alternative_name": chosen.get("supplier_name"),
                "points": points,
                "effect": effect,
                "effect_label": _effect_label(points, effect),
            }
        )
    if not parts:
        return {"sentence": "Every material has only one listed supplier, so no swap can be compared.", "parts": []}

    meaningful = [part for part in parts if part["effect"] in {"short", "stronger"}]
    highlight = max(meaningful, key=lambda part: abs(part["points"])) if meaningful else None
    for part in parts:
        part["highlight"] = highlight is not None and part["part_id"] == highlight["part_id"]
    if highlight is None:
        return {
            "sentence": "Every material is on the best chain. None of them is pulling it down.",
            "parts": parts,
            "highlight_part_id": None,
        }
    return {
        "sentence": _weak_sentence(highlight),
        "parts": parts,
        "highlight_part_id": highlight["part_id"],
    }


def _effect_label(points: float, effect: str) -> str:
    amount = f"{abs(points):.1f}"
    if effect == "on":
        return "On the best chain"
    if effect == "short":
        return f"Below the best chain · −{amount} points"
    if effect == "stronger":
        return f"Stronger than the best chain · {amount} points"
    if abs(points) < 0.05:
        return "Same stability"
    return f"Almost the same · {amount} points"


def _weak_sentence(highlight: dict) -> str:
    name = highlight["part_name"]
    if highlight["effect"] == "short":
        return (
            f"The {name} choice is below the best chain. "
            f"{highlight['supplier_name']} is {abs(highlight['points']):.1f} stability points "
            f"under {highlight['alternative_name']}."
        )
    if highlight["effect"] == "stronger":
        return (
            f"The {name} choice is stronger than the supplier on the best chain. "
            f"{highlight['supplier_name']} is {abs(highlight['points']):.1f} stability points "
            f"above {highlight['alternative_name']}."
        )
    return "No single material is pulling this chain down."


def _local_forces(supplier: dict, part_id: int, prepare_fn, scout_models: dict, scout_features: list[str], data_path: str, shortlist: list | None = None) -> dict:
    model = scout_models.get(int(part_id))
    part_name = supplier.get("part_name") or f"Material {part_id}"
    if model is None:
        return _empty_forces(part_id, part_name, supplier.get("supplier_name"), "This material has no scored recommendation yet.")

    frame = _scout_matrix(data_path, part_id, prepare_fn, scout_features)
    instance = _instance_vector(supplier, prepare_fn, scout_features)
    if frame is None or instance is None or len(frame) < 20:
        return _empty_forces(part_id, part_name, supplier.get("supplier_name"), "There is not enough comparable supplier data for this material.")

    probability = float(_predict(model, instance.reshape(1, -1), scout_features)[0])
    items, steady = _delta_items(
        model,
        frame[scout_features].to_numpy(dtype=float),
        instance,
        scout_features,
        SCOUT_META,
        threshold=0.5,
        positive_means="makes a recommendation more likely",
        negative_means="works against a recommendation",
        n_boot=8,
    )
    lamp, lamp_label = _shortlist_lamp(supplier, probability, shortlist or [], model, prepare_fn, scout_features)
    sentence = _force_sentence(supplier.get("supplier_name") or "This supplier", items, lamp_label, steady, "recommendation")
    return {
        "part_id": part_id,
        "part_name": part_name,
        "supplier_name": supplier.get("supplier_name"),
        "lamp": lamp,
        "lamp_label": lamp_label,
        "probability_label": f"{probability * 100:.0f}%",
        "sentence": sentence,
        "items": items,
    }


def _empty_forces(part_id, part_name, supplier_name, sentence) -> dict:
    return {
        "part_id": part_id,
        "part_name": part_name,
        "supplier_name": supplier_name,
        "lamp": "warning",
        "lamp_label": "Unknown",
        "probability_label": "—",
        "sentence": sentence,
        "items": [],
    }


def _probability_lamp(probability: float) -> tuple[str, str]:
    if probability >= 0.62:
        return "clear", "Likely recommendation"
    if probability >= 0.45:
        return "close", "Close call"
    return "unlikely", "Unlikely recommendation"


def _shortlist_lamp(supplier: dict, probability: float, shortlist: list, model, prepare_fn, features: list[str]) -> tuple[str, str]:
    listed = [row for row in shortlist if isinstance(row, dict)]
    if not listed:
        return _probability_lamp(probability)
    name = supplier.get("supplier_name")
    if name not in {row.get("supplier_name") for row in listed}:
        return "unlikely", "Not recommended"
    best_name = _best_listed_name(listed, model, prepare_fn, features)
    if best_name and best_name == name:
        return "clear", "Best option"
    return "close", "Likely recommendation"


def _best_listed_name(shortlist: list, model, prepare_fn, features: list[str]) -> str | None:
    rows = []
    vectors = []
    for index, row in enumerate(shortlist):
        if not isinstance(row, dict):
            continue
        vector = _instance_vector(row, prepare_fn, features)
        if vector is None:
            continue
        rows.append((index, row))
        vectors.append(vector)
    if not vectors:
        return None
    probabilities = _predict(model, np.vstack(vectors), features)
    best_name = None
    best_key = None
    for (index, row), score in zip(rows, probabilities):
        cost = row.get("effective_total_cost")
        if cost is None:
            cost = row.get("price") or 0
        key = (-float(score), float(cost), index)
        if best_key is None or key < best_key:
            best_key = key
            best_name = row.get("supplier_name")
    return best_name


def _global_part(part_id: int, prepare_fn, scout_models: dict, scout_features: list[str], data_path: str) -> dict:
    model = scout_models.get(int(part_id))
    frame = _scout_matrix(data_path, part_id, prepare_fn, scout_features)
    part_name = "this material"
    if frame is not None and "part_name" in frame.columns and not frame.empty:
        part_name = str(frame["part_name"].iloc[0])
    if model is None or frame is None or len(frame) < 30:
        return {
            "scope": "part",
            "part_id": part_id,
            "part_name": part_name,
            "intro": "There is not enough supplier data to describe how this material is usually judged.",
            "forces": {"sentence": "", "items": []},
            "rules": {"sentence": "", "agreement": "", "columns": [], "rows": []},
            "prototypes": [],
        }

    matrix = frame[scout_features].to_numpy(dtype=float)
    probs = _predict(model, matrix, scout_features)
    labels = (probs >= 0.5).astype(int)
    sample_idx = _spread_indices(probs, 8)
    collected = []
    for idx in sample_idx:
        medians, _, _ = _bootstrap_deltas(model, matrix, matrix[idx], scout_features, threshold=0.5, n_boot=6)
        collected.append(medians)
    items = _aggregate_force_items(collected, scout_features, SCOUT_META, "usually supports the result", "usually works against the result")
    force_sentence = _global_force_sentence(items, part_name, "recommendation")

    rules = _rule_matrix(matrix, labels, scout_features, SCOUT_META, "Recommended", "Not the usual recommendation", "suppliers")
    prototypes = _supplier_prototypes(frame, probs, scout_features)
    return {
        "scope": "part",
        "part_id": part_id,
        "part_name": part_name,
        "intro": f"This describes how {part_name} suppliers are usually judged, not one specific choice.",
        "forces": {"sentence": force_sentence, "items": items},
        "rules": rules,
        "prototypes": prototypes,
    }


def _global_chain(prepare_fn, judge_features_fn, judge_model, judge_features, data_path, is_compliant_fn) -> dict:
    pools = _compliant_pools(data_path, prepare_fn, is_compliant_fn)
    if judge_model is None or not pools:
        return {
            "scope": "chain",
            "part_id": 0,
            "part_name": "the full chain",
            "intro": "The chain explanation is not available yet.",
            "forces": {"sentence": "", "items": []},
            "rules": {"sentence": "", "agreement": "", "columns": [], "rows": []},
            "prototypes": [],
        }

    chains = _sample_chains(pools, 36)
    feature_rows = []
    risks = []
    summaries = []
    for chain_df in chains:
        feats = judge_features_fn(chain_df)
        vector = np.array([float(feats[name]) for name in judge_features], dtype=float)
        proba = float(_predict(judge_model, vector.reshape(1, -1), judge_features)[0])
        risk = _displayed_risk(proba, feats)
        feature_rows.append(vector)
        risks.append(risk)
        summaries.append(_chain_summary(chain_df, risk))

    matrix = np.vstack(feature_rows)
    risks_arr = np.array(risks)
    labels = (risks_arr <= 0.3).astype(int)
    sample_idx = _spread_indices(risks_arr, 6)
    collected = []
    for idx in sample_idx:
        medians, _, _ = _bootstrap_deltas(
            judge_model,
            matrix,
            matrix[idx],
            judge_features,
            threshold=0.3,
            n_boot=6,
            risk_from_proba=True,
        )
        collected.append(medians)
    items = _aggregate_force_items(
        collected,
        judge_features,
        JUDGE_META,
        "usually supports the result",
        "usually works against the result",
    )
    rules = _rule_matrix(matrix, labels, judge_features, JUDGE_META, "Usually stable", "Usually unsteady", "chains")
    prototypes = _chain_prototypes(summaries, risks_arr)
    return {
        "scope": "chain",
        "part_id": 0,
        "part_name": "the full chain",
        "intro": "This describes how full five-supplier chains are usually judged, not the chain you currently selected.",
        "forces": {"sentence": _global_force_sentence(items, "a chain", "stable outcome"), "items": items},
        "rules": rules,
        "prototypes": prototypes,
    }


def _displayed_risk(model_proba: float, feats: dict) -> float:
    # Same mix as evaluate_bundle, so the guide talks about the stability the dashboard shows.
    direct = (
        float(feats.get("max_country_risk", 0)) * 0.50
        + (1 - float(feats.get("avg_reliability", 1))) * 0.35
        + (1 - float(feats.get("tech_diversity", 1))) * 0.15
    )
    return float(np.clip(model_proba * 0.6 + direct * 0.4, 0.0, 1.0))


def _displayed_risk_matrix(model, matrix: np.ndarray, features: list[str]) -> np.ndarray:
    proba = _predict(model, matrix, features)
    index = {name: i for i, name in enumerate(features)}
    direct = (
        matrix[:, index["max_country_risk"]] * 0.50
        + (1 - matrix[:, index["avg_reliability"]]) * 0.35
        + (1 - matrix[:, index["tech_diversity"]]) * 0.15
    )
    return np.clip(proba * 0.6 + direct * 0.4, 0.0, 1.0)


def _compliant_pools(data_path: str, prepare_fn, is_compliant_fn) -> list[pd.DataFrame]:
    frame = _load_prepared(data_path, prepare_fn)
    if frame is None:
        return []
    pools = []
    for part_id in sorted(frame["part_id"].dropna().unique()):
        part = frame[frame["part_id"] == part_id]
        if "is_compliant_int" in part.columns:
            part = part[part["is_compliant_int"] >= 0.5]
        else:
            mask = part.apply(is_compliant_fn, axis=1)
            part = part[mask]
        if part.empty:
            return []
        pools.append(part.reset_index(drop=True))
    return pools


def _sample_chains(pools: list[pd.DataFrame], n: int) -> list[pd.DataFrame]:
    rng = np.random.default_rng(7)
    chains = []
    for _ in range(n):
        rows = []
        for pool in pools:
            pick = int(rng.integers(0, len(pool)))
            rows.append(pool.iloc[pick])
        chains.append(pd.DataFrame(rows))
    return chains


def _chain_summary(chain_df: pd.DataFrame, risk: float) -> dict:
    members = []
    for _, row in chain_df.iterrows():
        members.append(
            {
                "part_name": str(row.get("part_name") or f"Material {int(row.get('part_id', 0))}"),
                "supplier_name": str(row.get("supplier_name") or "Supplier"),
            }
        )
    stability = round((1.0 - risk) * 100.0, 1)
    if risk <= 0.3:
        lamp, lamp_label = "stable", "Stable"
    elif risk <= 0.65:
        lamp, lamp_label = "warning", "Unsteady"
    else:
        lamp, lamp_label = "critical", "Fragile"
    return {"members": members, "stability": stability, "lamp": lamp, "lamp_label": lamp_label, "risk": risk}


def _nearest_to_center(matrix: np.ndarray, pool: np.ndarray) -> int:
    centroid = np.median(matrix[pool], axis=0)
    scale = np.std(matrix, axis=0)
    scale[scale < 1e-6] = 1.0
    distances = np.linalg.norm((matrix[pool] - centroid) / scale, axis=1)
    return int(pool[int(np.argmin(distances))])


def _supplier_prototypes(frame: pd.DataFrame, probs: np.ndarray, features: list[str]) -> list[dict]:
    matrix = frame[features].to_numpy(dtype=float)
    positive_pool = np.where(probs >= 0.62)[0]
    if len(positive_pool) == 0:
        positive_pool = np.array([int(np.argmax(probs))])
    negative_pool = np.where(probs < 0.45)[0]
    if len(negative_pool) == 0:
        negative_pool = np.array([int(np.argmin(probs))])

    positive = _nearest_to_center(matrix, positive_pool)
    negative = _nearest_to_center(matrix, negative_pool)
    if negative == positive:
        others = negative_pool[negative_pool != positive]
        negative = int(others[int(np.argmin(probs[others]))]) if len(others) else int(np.argmin(probs))

    borderline = None
    for idx in np.argsort(np.abs(probs - 0.5)):
        idx = int(idx)
        if idx not in {positive, negative}:
            borderline = idx
            break

    specs = [
        (positive, "positive", "Positive case", "A supplier this material usually recommends."),
        (borderline, "borderline", "Borderline case", "Near the line between recommended and not recommended. Small differences can change the result."),
        (negative, "negative", "Negative case", "A supplier this material usually turns down."),
    ]
    cards = []
    for index, role, label, sentence in specs:
        if index is None:
            continue
        cards.append(_supplier_card(frame.iloc[index], float(probs[index]), role, label, sentence))
    for card in cards:
        card.pop("_index", None)
    return cards


def _supplier_card(row: pd.Series, probability: float, role: str, role_label: str, sentence: str) -> dict:
    lamp, lamp_label = _probability_lamp(probability)
    facts = []
    for key in ["reliability", "country_risk", "price", "lead_time_days", "co2_per_unit"]:
        if key in row:
            facts.append({"label": SCOUT_META[key]["label"], "value": _format_feature(key, row.get(key), SCOUT_META)})
    return {
        "_index": int(row.name) if isinstance(row.name, (int, np.integer)) else -1,
        "role": role,
        "role_label": role_label,
        "sentence": sentence,
        "title": str(row.get("supplier_name") or "Supplier"),
        "subtitle": _place(row),
        "lamp": lamp,
        "lamp_label": lamp_label,
        "facts": facts,
    }


def _chain_prototypes(summaries: list[dict], risks: np.ndarray) -> list[dict]:
    if not summaries:
        return []
    stable_idx = [i for i, risk in enumerate(risks) if risk <= 0.3]
    cards = []
    if stable_idx:
        calmest = min(stable_idx, key=lambda i: risks[i])
        cards.append(_chain_card(summaries[calmest], "typical", "Typical stable chain", "One of the calmer chains in this comparison."))
        others = [i for i in stable_idx if i != calmest]
        if others:
            mid = others[len(others) // 2]
            cards.append(_chain_card(summaries[mid], "typical", "Another stable chain", "Also stable, built from a different supplier mix."))
    boundary = int(np.argmin(np.abs(risks - 0.45)))
    if all(id(summaries[boundary]) != id(card.get("_ref")) for card in cards):
        cards.append(_chain_card(summaries[boundary], "borderline", "Borderline chain", "Near the line between stable and unsteady."))
    if not cards:
        calmest = int(np.argmin(risks))
        cards.append(_chain_card(summaries[calmest], "typical", "Calmest chain found", "Few sampled chains are fully stable. This is the calmest of them."))
    for card in cards:
        card.pop("_ref", None)
    return cards[:3]


def _chain_card(summary: dict, role: str, role_label: str, sentence: str) -> dict:
    return {
        "_ref": summary,
        "role": role,
        "role_label": role_label,
        "sentence": sentence,
        "title": role_label,
        "subtitle": f"Stability {summary['stability']:.0f}%",
        "lamp": summary["lamp"],
        "lamp_label": summary["lamp_label"],
        "members": summary["members"],
        "facts": [{"label": "Stability", "value": f"{summary['stability']:.0f}%"}],
    }


def _rule_matrix(matrix, labels, features, meta, positive_label, negative_label, unit_name) -> dict:
    if len(matrix) < 16 or len(np.unique(labels)) < 2:
        return {
            "sentence": "No simple pattern stands out yet.",
            "agreement": "",
            "columns": [],
            "rows": [],
        }
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(4, len(matrix) // 25), random_state=42)
    tree.fit(matrix, labels)
    agreement = float(tree.score(matrix, labels))
    total = len(matrix)
    leaves = []

    def walk(node, conds):
        left = tree.tree_.children_left[node]
        right = tree.tree_.children_right[node]
        if left == -1:
            counts = tree.tree_.value[node][0]
            pred = int(np.argmax(counts))
            support = int(tree.tree_.n_node_samples[node])
            leaves.append((pred, support, conds))
            return
        feature = features[int(tree.tree_.feature[node])]
        threshold = float(tree.tree_.threshold[node])
        walk(left, conds + [(feature, "<=", threshold)])
        walk(right, conds + [(feature, ">", threshold)])

    walk(0, [])
    leaves.sort(key=lambda item: item[1], reverse=True)
    chosen = [leaf for leaf in leaves if leaf[0] == 1][:3]
    if len(chosen) < 3:
        for leaf in leaves:
            if leaf[0] == 0 and leaf not in chosen:
                chosen.append(leaf)
            if len(chosen) == 3:
                break

    columns = []
    rows = []
    for pred, support, conds in chosen:
        merged = _merge_conditions(conds)
        cells = {}
        for feature, op, threshold in merged:
            label = meta[feature]["label"]
            if label not in columns:
                columns.append(label)
            cells[label] = _condition_phrase(feature, op, threshold, meta)
        rows.append(
            {
                "outcome": positive_label if pred == 1 else negative_label,
                "tone": "helps" if pred == 1 else "hurts",
                "cells": cells,
                "coverage": round(support / total, 2),
                "coverage_label": _coverage_phrase(support / total, unit_name),
            }
        )
    rows = [row for row in rows if row["cells"]]
    if not rows:
        return {
            "sentence": "Most cases fall on the same side, so no extra pattern stands out.",
            "agreement": "",
            "columns": [],
            "rows": [],
        }
    return {
        "sentence": "",
        "agreement": f"These patterns agree with the system on about {agreement * 100:.0f}% of {unit_name}.",
        "columns": columns,
        "rows": rows,
    }


def _merge_conditions(conds: list[tuple]) -> list[tuple]:
    bounds: dict[str, dict] = {}
    order = []
    for feature, op, threshold in conds:
        if feature not in bounds:
            bounds[feature] = {}
            order.append(feature)
        if op == "<=":
            bounds[feature]["max"] = min(threshold, bounds[feature].get("max", threshold))
        else:
            bounds[feature]["min"] = max(threshold, bounds[feature].get("min", threshold))
    merged = []
    for feature in order:
        if "min" in bounds[feature]:
            merged.append((feature, ">", bounds[feature]["min"]))
        if "max" in bounds[feature]:
            merged.append((feature, "<=", bounds[feature]["max"]))
    return merged[:3]


def _condition_phrase(feature: str, op: str, threshold: float, meta: dict) -> str:
    if meta[feature]["kind"] == "flag":
        # Tree cuts fall between 0 and 1. Below the cut means the flag is off.
        return "No" if op == "<=" else "Yes"
    text = _format_feature(feature, threshold, meta)
    if op == "<=":
        return f"at most {text}"
    return f"above {text}"


def _coverage_phrase(share: float, unit_name: str) -> str:
    tenths = int(round(share * 10))
    if tenths <= 0:
        return f"Rare among {unit_name}"
    if tenths >= 10:
        return f"Almost all {unit_name}"
    return f"About {tenths} in 10 {unit_name}"


def _delta_items(model, background, instance, features, meta, threshold, positive_means, negative_means, n_boot, risk_from_proba=False) -> tuple[list[dict], bool]:
    medians, q25, q75 = _bootstrap_deltas(
        model,
        background,
        instance,
        features,
        threshold,
        n_boot,
        risk_from_proba,
    )
    iqr = q75 - q25
    order = np.argsort(-np.abs(medians))
    total = float(np.abs(medians).sum()) or 1.0
    items = []
    steadies = []
    for idx in order[:3]:
        share = float(abs(medians[idx]) / total)
        if share < 0.08 and items:
            continue
        direction, direction_label = _direction(medians[idx], positive_means, negative_means)
        certainty, certainty_label = _certainty(medians[idx], iqr[idx])
        steadies.append(certainty == "steady")
        items.append(
            {
                "label": meta[features[idx]]["label"],
                "direction": direction,
                "direction_label": direction_label,
                "share": round(share, 3),
                "certainty": certainty,
                "certainty_label": certainty_label,
            }
        )
    return items, all(steadies) if steadies else True


def _aggregate_force_items(samples: list[np.ndarray], features, meta, positive_means, negative_means) -> list[dict]:
    if not samples:
        return []
    stack = np.vstack(samples)
    mean_signed = stack.mean(axis=0)
    mean_abs = np.abs(stack).mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    items = []
    for idx in np.argsort(-mean_abs)[:3]:
        share = float(mean_abs[idx] / total)
        if share < 0.08 and items:
            continue
        if abs(mean_signed[idx]) < 0.01:
            direction, direction_label = "unclear", "Varies from case to case"
        else:
            direction, direction_label = _direction(mean_signed[idx], positive_means, negative_means)
        items.append(
            {
                "label": meta[features[idx]]["label"],
                "direction": direction,
                "direction_label": direction_label,
                "share": round(share, 3),
                "certainty": "steady",
                "certainty_label": "Usual pattern",
            }
        )
    return items


def _bootstrap_deltas(model, background, instance, features, threshold, n_boot, risk_from_proba=False):
    rng = np.random.default_rng(21)
    n, width = background.shape
    draw = min(n, 70)
    collected = []
    for _ in range(n_boot):
        sample = background[rng.integers(0, n, size=draw)]
        blocks = [sample]
        for j in range(width):
            perturbed = sample.copy()
            perturbed[:, j] = instance[j]
            blocks.append(perturbed)
        big = np.vstack(blocks)
        if risk_from_proba:
            scores = _displayed_risk_matrix(model, big, features)
            base = np.mean(scores[:draw] <= threshold)
            rest = scores[draw:].reshape(width, draw)
            masses = np.mean(rest <= threshold, axis=1)
        else:
            probs = _predict(model, big, features)
            base = np.mean(probs[:draw] >= threshold)
            rest = probs[draw:].reshape(width, draw)
            masses = np.mean(rest >= threshold, axis=1)
        collected.append(masses - base)
    raw = np.vstack(collected)
    return np.median(raw, axis=0), np.percentile(raw, 25, axis=0), np.percentile(raw, 75, axis=0)


def _direction(value: float, positive_means: str, negative_means: str) -> tuple[str, str]:
    if value >= 0.015:
        return "supports", positive_means.capitalize()
    if value <= -0.015:
        return "against", negative_means.capitalize()
    return "unclear", "Has little effect on its own"


def _certainty(median: float, iqr: float) -> tuple[str, str]:
    if iqr > max(0.04, abs(median)):
        return "unsteady", "Unsteady reading"
    return "steady", "Steady reading"


def _force_sentence(name: str, items: list[dict], lamp_label: str, steady: bool, noun: str) -> str:
    if not items:
        return f"{lamp_label}. No single property stands out for {name}."
    lead = items[0]
    extra = ""
    if not steady:
        extra = " One of these readings is unsteady, so treat it as a close look rather than a hard fact."
    return (
        f"{lamp_label}. Compared with similar suppliers, {lead['label'].lower()} "
        f"{_verb_for(lead)} this {noun}.{extra}"
    )


def _global_force_sentence(items: list[dict], subject: str, noun: str) -> str:
    if not items:
        return f"No single property usually decides {subject}."
    bits = []
    for item in items[:2]:
        bits.append(f"{item['label']} {item['direction_label'][:1].lower()}{item['direction_label'][1:]}")
    return f"For {subject}, {_join(bits)}."


def _verb_for(item: dict) -> str:
    if item["direction"] == "supports":
        return "supports"
    if item["direction"] == "against":
        return "works against"
    return "barely moves"


def _predict(model, matrix: np.ndarray, features: list[str]) -> np.ndarray:
    frame = pd.DataFrame(matrix, columns=features)
    return predict_proba_named(model, frame, fallback_columns=features)[:, 1]


def _scout_matrix(data_path: str, part_id: int, prepare_fn, features: list[str]) -> pd.DataFrame | None:
    frame = _load_prepared(data_path, prepare_fn)
    if frame is None:
        return None
    part = frame[frame["part_id"] == int(part_id)].copy()
    if part.empty:
        return None
    keep = [col for col in ["part_name", "supplier_name", "city", "country", "part_id", *features] if col in part.columns]
    return part[keep].reset_index(drop=True)


def _load_prepared(data_path: str, prepare_fn) -> pd.DataFrame | None:
    token = _cache_token(data_path)
    with _CACHE_LOCK:
        if _PREPARED_CACHE["token"] == token and _PREPARED_CACHE["frame"] is not None:
            return _PREPARED_CACHE["frame"]
    if not os.path.exists(data_path):
        return None
    frame = prepare_fn(pd.read_csv(data_path))
    with _CACHE_LOCK:
        _PREPARED_CACHE["token"] = token
        _PREPARED_CACHE["frame"] = frame
    return frame


def _instance_vector(supplier: dict, prepare_fn, features: list[str]) -> np.ndarray | None:
    try:
        prepared = prepare_fn(pd.DataFrame([supplier]))
        return prepared[features].iloc[0].to_numpy(dtype=float)
    except (KeyError, TypeError, ValueError):
        return None


def _spread_indices(values: np.ndarray, count: int) -> np.ndarray:
    order = np.argsort(values)
    if len(order) <= count:
        return order
    picks = np.linspace(0, len(order) - 1, count).astype(int)
    return order[picks]


def _place(row: pd.Series) -> str:
    city = str(row.get("city") or "").strip()
    country = str(row.get("country") or "").strip()
    if city and country:
        return f"{city}, {country}"
    return city or country or "Listed supplier"


def _num(value):
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _noticeable(key: str, current, alternative) -> bool:
    meta = SCOUT_META[key]
    return _noticeable_kind(meta["kind"], current, alternative)


def _noticeable_kind(kind: str, current, alternative) -> bool:
    a = _num(current)
    b = _num(alternative)
    if a is None or b is None:
        return current != alternative
    if kind == "ratio":
        return abs(a - b) >= 0.015
    if kind == "money":
        return abs(a - b) >= max(5.0, abs(a) * 0.01)
    if kind == "days":
        return abs(a - b) >= 1
    if kind == "kg":
        return abs(a - b) >= 0.4
    if kind == "points":
        return abs(a - b) >= 0.05
    if kind == "flag":
        return abs(a - b) >= 0.5
    return abs(a - b) >= 0.02


def _format_feature(key: str, value, meta: dict) -> str:
    spec = meta[key]
    if spec["kind"] == "flag":
        return "Yes" if _num(value) and _num(value) >= 0.5 else "No"
    return _format_kind(value, spec["kind"])


def _format_kind(value, kind: str) -> str:
    number = _num(value)
    if number is None:
        return "—"
    if kind == "ratio":
        return f"{number * 100:.0f}%"
    if kind == "money":
        return f"{number:,.0f} €"
    if kind == "days":
        return f"{number:.0f} days"
    if kind == "kg":
        return f"{number:.1f} kg"
    if kind == "points":
        return f"{number:.1f}%"
    if kind == "flag":
        return "Yes" if number >= 0.5 else "No"
    return f"{number:.2f}"


def _format_delta(key: str, current, alternative, meta: dict) -> str:
    return _format_kind_delta(meta[key]["kind"], current, alternative)


def _format_kind_delta(kind: str, current, alternative) -> str:
    a = _num(current)
    b = _num(alternative)
    if a is None or b is None:
        return "Changed"
    delta = b - a
    sign = "+" if delta > 0 else "−" if delta < 0 else ""
    mag = abs(delta)
    if kind == "ratio":
        return f"{sign}{mag * 100:.0f} points"
    if kind == "money":
        return f"{sign}{mag:,.0f} €"
    if kind == "days":
        unit = "day" if round(mag) == 1 else "days"
        return f"{sign}{mag:.0f} {unit}"
    if kind == "kg":
        return f"{sign}{mag:.1f} kg"
    if kind == "points":
        return f"{sign}{mag:.1f} points"
    if kind == "flag":
        return "Changes"
    return f"{sign}{mag:.2f}"


def _join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


# Imported names kept available for callers that want the feature lists explicitly.
_ = (SCOUT_FEATURES, JUDGE_FEATURES)
