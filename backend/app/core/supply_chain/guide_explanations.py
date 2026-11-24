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

# Must match the directions in training.calculate_scout_label, or the guide calls a worse value better.
_LOWER_CARRIES_MORE = {
    "price",
    "reliability",
    "lead_time_days",
    "country_risk",
    "co2_per_unit",
    "discount_threshold",
    "tech_stack_score",
}

SCOUT_META = {
    "price": {"label": "Price", "kind": "money"},
    "reliability": {"label": "Reliability", "kind": "ratio"},
    "lead_time_days": {"label": "Lead time", "kind": "days"},
    "country_risk": {"label": "Country risk", "kind": "ratio"},
    "co2_per_unit": {"label": "CO₂", "kind": "kg"},
    "discount_threshold": {"label": "Discount threshold", "kind": "count"},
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

# Each tuple is (higher value is more stable, higher value is less stable, barely moves).
# For norm_mismatch a higher value means mixed norms, so the first phrase must praise the mix.
_CHAIN_DIRECTION_PHRASE = {
    "tech_diversity": (
        "Similar technology is more stable than different technology.",
        "Similar technology is less stable than different technology.",
        "Similar technology barely moves stability.",
    ),
    "norm_mismatch": (
        "A mix of standards is more stable than one shared standard.",
        "One shared standard is more stable than a mix.",
        "A mix of standards barely moves stability.",
    ),
    "max_country_risk": (
        "A higher country risk is more stable.",
        "A higher country risk is less stable.",
        "Country risk barely moves stability.",
    ),
    "avg_reliability": (
        "Higher reliability is more stable.",
        "Higher reliability is less stable.",
        "Reliability barely moves stability.",
    ),
    "total_cost_norm": (
        "Higher cost is more stable.",
        "Higher cost is less stable.",
        "Cost barely moves stability.",
    ),
    "avg_co2_impact": (
        "Higher CO₂ is more stable.",
        "Higher CO₂ is less stable.",
        "CO₂ barely moves stability.",
    ),
    "avg_tech_level": (
        "A higher technology level is more stable.",
        "A higher technology level is less stable.",
        "Technology level barely moves stability.",
    ),
    "risk_reliability_ratio": (
        "A higher risk compared with reliability is more stable.",
        "A higher risk compared with reliability is less stable.",
        "Risk compared with reliability barely moves stability.",
    ),
    "cost_co2_interaction": (
        "High cost together with high CO₂ is more stable.",
        "High cost together with high CO₂ is less stable.",
        "High cost together with high CO₂ barely moves stability.",
    ),
}


def explain_local(payload: dict, evaluate_fn, prepare_fn, scout_models: dict, scout_features: list[str], data_path: str, judge_model=None, judge_features: list[str] | None = None) -> dict:
    """Build the plain-language explanation of the user's chain for My Chain.

    The recommended chain is recomputed with ``optimize_candidates`` so the
    named recommendation always matches the dashboard's AI chain.

    Args:
        payload: ``{"chain": [supplier rows], "candidates": {part_id: [rows]}}``.
        evaluate_fn: ``fn(suppliers)`` returning an ``evaluate_bundle`` result.
        prepare_fn: Adds derived scout columns.
        scout_models: Scout models keyed by part id.
        scout_features: Feature order of the scouts.
        data_path: Supplier dataset.
        judge_model: The judge model; needed for the chain-level comparison.
        judge_features: Feature order of the judge.

    Returns:
        ``chain_status``, ``counterfactual`` (What if? text and comparison rows),
        ``weak_link``, ``forces_by_part`` (Local Drivers) and ``focus_part_id``.
        Returns ``{"error": ...}`` if a part has no selected supplier or the
        chain cannot be scored.
    """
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

    reference = _reference_chain(part_ids, candidates, evaluate_fn)
    counterfactual = _scout_counterfactual(
        chain,
        candidates,
        part_ids,
        prepare_fn,
        scout_models,
        scout_features,
        reference,
        evaluate_fn,
        current_eval,
        judge_model,
        judge_features or [],
    )
    weak_link = _weak_link_story(chain, candidates, part_ids, prepare_fn, scout_models, scout_features, reference)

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
            reference.get(part_id),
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
    """Build the Decision Patterns content for one part or for full chains.

    Results are cached in memory per dataset version, scope, part and judge
    model; a restart is needed to see new wording for an unchanged dataset.

    Args:
        scope: ``"part"`` for one part's scout or ``"chain"`` for the judge.
        part_id: Part to describe; ignored for ``"chain"``.
        prepare_fn: Adds derived scout columns.
        judge_features_fn: ``fn(df)`` returning judge features for one chain.
        scout_models: Scout models keyed by part id.
        judge_model: The judge model.
        scout_features: Feature order of the scouts.
        judge_features: Feature order of the judge.
        data_path: Supplier dataset.
        is_compliant_fn: Returns whether a row passes compliance.

    Returns:
        ``forces`` (Global Drivers), ``rules`` (Common rules) and
        ``prototypes`` (Typical cases) plus scope metadata. Lists are empty when
        there is not enough data or no model.
    """
    # The file mtime and the model id invalidate the cache after a new dataset or retraining.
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


def _material_group(chosen: dict) -> str:
    name = str(chosen.get("part_name") or "Material").strip()
    if not name:
        return "Material"
    return name[:1].upper() + name[1:]


def _part_tone(key: str, current, alternative) -> str:
    delta = (_num(alternative) or 0) - (_num(current) or 0)
    if abs(delta) < 1e-9:
        return "neutral"
    lower_helps = key in _LOWER_CARRIES_MORE
    helps = delta < 0 if lower_helps else delta > 0
    return "helps" if helps else "hurts"


def _reference_chain(part_ids: list[int], candidates: dict, evaluate_fn) -> dict:
    from app.core.supply_chain.evaluation import optimize_candidates

    shortlist = {part_id: candidates.get(part_id) or [] for part_id in part_ids}
    if any(not shortlist[part_id] for part_id in part_ids):
        return {}
    # Same optimizer as the dashboard, so the guide never names a different recommendation.
    result = optimize_candidates(shortlist, None, lambda suppliers, _qty: evaluate_fn(suppliers, _qty))
    return _index_chain(result.get("recommended_selection") or [])


def _weak_link_story(chain, candidates, part_ids, prepare_fn, scout_models, scout_features, reference) -> dict:
    parts = []
    for part_id in part_ids:
        model = scout_models.get(int(part_id))
        current = chain.get(part_id)
        recommended = reference.get(part_id)
        listed = [row for row in candidates.get(part_id, []) if isinstance(row, dict)]
        if model is None or current is None or recommended is None or not listed:
            continue
        ranked = _ranked_listed(listed, model, prepare_fn, scout_features)
        same = current.get("supplier_name") == recommended.get("supplier_name")
        current_item = next((item for item in ranked if item["name"] == current.get("supplier_name")), None)
        recommended_item = next((item for item in ranked if item["name"] == recommended.get("supplier_name")), None)
        if same:
            points = 0.0
            effect = "on"
            reason = ""
        else:
            current_score = current_item["score"] if current_item is not None else 0.0
            recommended_score = recommended_item["score"] if recommended_item is not None else current_score
            points = round(abs(recommended_score - current_score) * 100, 1)
            effect = "short" if points > 0.5 else "close"
            reason = _main_difference(model, scout_features, current, recommended)
        parts.append(
            {
                "part_id": part_id,
                "part_name": current.get("part_name") or recommended.get("part_name") or f"Material {part_id}",
                "supplier_name": current.get("supplier_name"),
                "alternative_name": recommended.get("supplier_name"),
                "points": points,
                "effect": effect,
                "effect_label": "Recommended supplier" if effect == "on" else "Not the recommended supplier",
                "reason": reason,
            }
        )
    if not parts:
        return {"sentence": "Every material has only one listed supplier, so no swap can be compared.", "parts": []}

    off = [part for part in parts if part["effect"] != "on"]
    highlight = max(off, key=lambda part: part["points"]) if off else None
    for part in parts:
        part["highlight"] = highlight is not None and part["part_id"] == highlight["part_id"]
    if highlight is None:
        return {
            "sentence": "Every material already uses the recommended supplier — open the slider with the arrow on the left to explore others.",
            "parts": parts,
            "highlight_part_id": None,
        }
    return {
        "sentence": _weak_sentence(highlight),
        "parts": parts,
        "highlight_part_id": highlight["part_id"],
    }


def _weak_sentence(highlight: dict) -> str:
    name = highlight["part_name"]
    return f"Start with the {name}. Its recommended supplier is {highlight['alternative_name']}."


def _main_difference(model, features: list[str], current: dict, top_row: dict) -> str:
    for key in _ordered_features(model, features):
        if key not in SCOUT_META:
            continue
        current_value = _scout_value(current, key)
        top_value = _scout_value(top_row, key)
        if current_value is None or top_value is None or not _noticeable(key, current_value, top_value):
            continue
        label = SCOUT_META[key]["label"]
        there = _format_feature(key, top_value, SCOUT_META)
        now = _format_feature(key, current_value, SCOUT_META)
        return f"Main difference: {label} is {there} for the recommended supplier and {now} for the current choice."
    return ""


def _feature_weights(model, features: list[str]) -> dict[str, float]:
    importances = getattr(model, "feature_importances_", None) if model is not None else None
    if importances is None or len(importances) != len(features):
        return {name: 1.0 for name in features}
    return {name: float(importances[pos]) for pos, name in enumerate(features)}


def _ordered_features(model, features: list[str]) -> list[str]:
    weights = _feature_weights(model, features)
    return sorted(features, key=lambda name: weights.get(name, 0.0), reverse=True)


def _weight_phrase(key: str) -> str:
    if key in _LOWER_CARRIES_MORE:
        return "Lower is better"
    return "Higher is better"


def _focus_items(model, features: list[str], meta: dict, limit: int = 3) -> list[dict]:
    weights = _feature_weights(model, features)
    total = sum(weights.values()) or 1.0
    items = []
    for key in _ordered_features(model, features):
        if key not in meta:
            continue
        items.append(
            {
                "label": meta[key]["label"],
                "direction": "focus",
                "direction_label": _weight_phrase(key),
                "share": round(weights[key] / total, 3),
                "certainty": "steady",
                "certainty_label": "",
            }
        )
        if len(items) == limit:
            break
    return items


def _portrait_items(model, features: list[str], supplier: dict, frame: pd.DataFrame | None) -> list[dict]:
    weights = _feature_weights(model, features)
    total = sum(weights.values()) or 1.0
    items = []
    for key in _ordered_features(model, features):
        if key not in SCOUT_META:
            continue
        value = _scout_value(supplier, key)
        if _num(value) is None:
            continue
        direction = "focus"
        direction_label = _weight_phrase(key)
        if frame is not None and key in frame.columns:
            median = pd.to_numeric(frame[key], errors="coerce").median()
            if _num(median) is not None and _noticeable(key, value, median):
                lower = _num(value) < _num(median)
                good = lower if key in _LOWER_CARRIES_MORE else not lower
                direction = "supports" if good else "against"
                place = "lower" if lower else "higher"
                verdict = "better" if good else "worse"
                direction_label = f"{place.capitalize()} than most suppliers, so this is {verdict}"
            elif _num(median) is not None:
                direction_label = "Close to most suppliers"
        items.append(
            {
                "label": SCOUT_META[key]["label"],
                "value_label": _format_feature(key, value, SCOUT_META),
                "direction": direction,
                "direction_label": direction_label,
                "share": round(weights[key] / total, 3),
                "certainty": "steady",
                "certainty_label": "",
            }
        )
        if len(items) == 3:
            break
    return items


def _local_forces(supplier: dict, part_id: int, prepare_fn, scout_models: dict, scout_features: list[str], _data_path: str, shortlist: list | None = None, recommended: dict | None = None) -> dict:
    model = scout_models.get(int(part_id))
    part_name = supplier.get("part_name") or f"Material {part_id}"
    if model is None:
        return _empty_forces(part_id, part_name, supplier.get("supplier_name"), "This material has no scored recommendation yet.")

    instance = _instance_vector(supplier, prepare_fn, scout_features)
    probability = float(_predict(model, instance.reshape(1, -1), scout_features)[0]) if instance is not None else None
    recommended_name = recommended.get("supplier_name") if isinstance(recommended, dict) else None
    lamp, lamp_label = _shortlist_lamp(
        supplier,
        probability or 0.0,
        shortlist or [],
        model,
        prepare_fn,
        scout_features,
        recommended_name,
    )
    name = supplier.get("supplier_name") or "This supplier"
    same = recommended_name is not None and name == recommended_name
    if recommended_name and same:
        sentence = f"{name} is the recommended {part_name} supplier. These properties matter most."
    elif recommended_name:
        sentence = f"{name} is not the recommended {part_name} supplier. {recommended_name} is. These properties matter most."
    else:
        sentence = f"These properties matter most for {name}."
    frame = _scout_matrix(_data_path, part_id, prepare_fn, scout_features)
    items = _portrait_items(model, scout_features, supplier, frame)
    return {
        "part_id": part_id,
        "part_name": part_name,
        "supplier_name": supplier.get("supplier_name"),
        "lamp": lamp,
        "lamp_label": lamp_label,
        "probability_label": f"{probability * 100:.0f} %" if probability is not None else "—",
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


def _shortlist_lamp(supplier: dict, probability: float, shortlist: list, model, prepare_fn, features: list[str], recommended_name: str | None = None) -> tuple[str, str]:
    listed = [row for row in shortlist if isinstance(row, dict)]
    if not listed:
        return _probability_lamp(probability)
    name = supplier.get("supplier_name")
    if name not in {row.get("supplier_name") for row in listed}:
        return "unlikely", "Not recommended"
    if recommended_name:
        if name == recommended_name:
            return "clear", "Recommended"
        return "close", "Likely recommendation"
    best_name = _best_listed_name(listed, model, prepare_fn, features)
    if best_name and best_name == name:
        return "clear", "Best option"
    return "close", "Likely recommendation"


def _ranked_listed(shortlist: list, model, prepare_fn, features: list[str]) -> list[dict]:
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
        return []
    probabilities = _predict(model, np.vstack(vectors), features)
    ranked = []
    for (index, row), score in zip(rows, probabilities):
        cost = row.get("effective_total_cost")
        if cost is None:
            cost = row.get("price") or 0
        ranked.append(
            {
                "name": row.get("supplier_name"),
                "row": row,
                "score": float(score),
                "cost": float(cost),
                "index": index,
            }
        )
    ranked.sort(key=lambda item: (-item["score"], item["cost"], item["index"]))
    return ranked


def _best_listed_name(shortlist: list, model, prepare_fn, features: list[str]) -> str | None:
    ranked = _ranked_listed(shortlist, model, prepare_fn, features)
    if not ranked:
        return None
    return ranked[0]["name"]


def _scout_counterfactual(chain, candidates, part_ids, prepare_fn, scout_models, scout_features, reference, evaluate_fn, current_eval, judge_model, judge_features) -> dict:
    choices = []
    for part_id in part_ids:
        model = scout_models.get(int(part_id))
        current = chain.get(part_id)
        recommended = reference.get(part_id)
        listed = [row for row in candidates.get(part_id, []) if isinstance(row, dict)]
        if model is None or current is None or recommended is None or not listed:
            continue
        ranked = _ranked_listed(listed, model, prepare_fn, scout_features)
        scout_top_name = ranked[0]["name"] if ranked else None
        same = current.get("supplier_name") == recommended.get("supplier_name")
        current_item = next((item for item in ranked if item["name"] == current.get("supplier_name")), None)
        recommended_item = next((item for item in ranked if item["name"] == recommended.get("supplier_name")), None)
        if same or current_item is None or recommended_item is None:
            gap = 0.0 if same else 1.0
        else:
            gap = abs(recommended_item["score"] - current_item["score"])
        importances = getattr(model, "feature_importances_", None)
        weight = {name: float(importances[pos]) for pos, name in enumerate(scout_features)} if importances is not None and len(importances) == len(scout_features) else {}
        choices.append(
            {
                "part_id": part_id,
                "part_name": current.get("part_name") or recommended.get("part_name") or f"Material {part_id}",
                "from_name": current.get("supplier_name"),
                "to_name": recommended.get("supplier_name"),
                "from_supplier": current,
                "to_supplier": recommended,
                "same": same,
                "gap": gap,
                "weight": weight,
                "scout_top_name": scout_top_name,
            }
        )
    if not choices:
        return {
            "available": False,
            "narrative": "There is no other listed supplier to compare with this chain.",
            "rows": [],
        }
    off = [choice for choice in choices if not choice["same"]]
    chosen = max(off, key=lambda choice: choice["gap"]) if off else choices[0]
    part = chosen["part_name"]
    if not off:
        narrative = "Every material already uses the recommended supplier — open the slider with the arrow on the left to explore others."
        rows = []
        from_name = None
        to_name = None
    else:
        supplier_rows = _scout_delta_rows(chosen, scout_features)
        chain_rows, trial_eval = _chain_delta_rows(
            chain, part_ids, chosen, evaluate_fn, current_eval, judge_model, judge_features
        )
        narrative = _difference_narrative(chosen, supplier_rows, chain_rows, current_eval, trial_eval)
        rows = supplier_rows + chain_rows
        from_name = chosen["from_name"]
        to_name = chosen["to_name"]
    return {
        "available": True,
        "improves": not chosen["same"],
        "part_id": chosen["part_id"],
        "part_name": part,
        "from_name": from_name,
        "to_name": to_name,
        "narrative": narrative,
        "rows": rows,
    }


def _scout_value(row: dict, key: str):
    if row.get(key) is not None:
        return row.get(key)
    if key == "tech_stack_score":
        from app.core.supply_chain.constants import TECH_STACK_SCORE_MAP

        return TECH_STACK_SCORE_MAP.get(row.get("tech_stack"))
    return None


def _scout_delta_rows(chosen: dict, scout_features: list[str]) -> list[dict]:
    weight = chosen.get("weight") or {}
    ordered = sorted(scout_features, key=lambda name: weight.get(name, 0.0), reverse=True)
    rows = []
    old = chosen["from_supplier"]
    new = chosen["to_supplier"]
    for key in ordered:
        if key not in SCOUT_META:
            continue
        current = _scout_value(old, key)
        alternative = _scout_value(new, key)
        if current is None or alternative is None or not _noticeable(key, current, alternative):
            continue
        meta = SCOUT_META[key]
        rows.append(
            {
                "group": "",
                "label": meta["label"],
                "current": _format_feature(key, current, SCOUT_META),
                "alternative": _format_feature(key, alternative, SCOUT_META),
                "change": _format_delta(key, current, alternative, SCOUT_META),
                "tone": _part_tone(key, current, alternative),
            }
        )
    return rows


# Mirrors the direct risk formula in evaluation.evaluate_bundle; change both together.
_DIRECT_WEIGHT = {
    "max_country_risk": 0.50,
    "avg_reliability": 0.35,
    "tech_diversity": 0.15,
}


def _chain_delta_rows(chain, part_ids, chosen, evaluate_fn, current_eval, judge_model, judge_features) -> tuple[list[dict], dict]:
    trial = dict(chain)
    trial[chosen["part_id"]] = chosen["to_supplier"]
    trial_eval = evaluate_fn([trial[part_id] for part_id in part_ids])
    if not judge_features or trial_eval.get("error"):
        return [], trial_eval
    current_features = current_eval.get("features") or {}
    next_features = trial_eval.get("features") or {}
    ranked = []
    for key, weight in _DIRECT_WEIGHT.items():
        current = current_features.get(key)
        alternative = next_features.get(key)
        if current is None or alternative is None:
            continue
        shift = 0.4 * (_direct_term(key, alternative, weight) - _direct_term(key, current, weight))
        if abs(shift) < 0.001:
            continue
        ranked.append((abs(shift), _chain_row(key, current, alternative, shift < 0)))
    model_shift = _model_risk(trial_eval) - _model_risk(current_eval)
    # Judge-only features are listed only if the model part moves the displayed risk by at least 1 point.
    if abs(model_shift) * 0.6 >= 0.01 and judge_model is not None:
        for key, margin in _model_margins(judge_model, judge_features, current_features, next_features).items():
            if key in _DIRECT_WEIGHT or abs(margin) < 0.2:
                continue
            current = current_features.get(key)
            alternative = next_features.get(key)
            ranked.append((abs(margin), _chain_row(key, current, alternative, margin < 0)))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in ranked], trial_eval


def _direct_term(key: str, value, weight: float) -> float:
    number = _num(value) or 0.0
    if key == "max_country_risk":
        return number * weight
    return (1.0 - number) * weight


def _chain_row(key: str, current, alternative, helps: bool) -> dict:
    meta = JUDGE_META[key]
    return {
        "group": "Important synergy factors",
        "label": meta["label"],
        "current": _format_feature(key, current, JUDGE_META),
        "alternative": _format_feature(key, alternative, JUDGE_META),
        "change": _format_delta(key, current, alternative, JUDGE_META),
        "tone": "helps" if helps else "hurts",
        "synergy": True,
    }


def _model_margins(model, features: list[str], current_features: dict, next_features: dict) -> dict[str, float]:
    current = _contrib(model, features, current_features)
    nxt = _contrib(model, features, next_features)
    margins = {}
    for index, key in enumerate(features):
        if key == "total_cost_norm" or key not in JUDGE_META:
            continue
        before = current_features.get(key)
        after = next_features.get(key)
        if before is None or after is None or not _noticeable(key, before, after, JUDGE_META):
            continue
        margins[key] = float(nxt[index] - current[index])
    return margins


def _contrib(model, features: list[str], feats: dict):
    row = dict(feats)
    row["total_cost_norm"] = 0.5
    frame = pd.DataFrame([row])[features]
    return model.predict(frame, pred_contrib=True)[0]


def _model_risk(evaluation: dict | None) -> float:
    if not evaluation:
        return 0.0
    judge = evaluation.get("judge") or {}
    if judge.get("model_risk") is not None:
        return float(judge["model_risk"])
    return 0.0


def _difference_narrative(
    chosen: dict,
    supplier_rows: list[dict],
    chain_rows: list[dict],
    current_eval: dict | None = None,
    trial_eval: dict | None = None,
) -> str:
    part = chosen["part_name"]
    recommended = chosen["to_name"]
    current = chosen["from_name"]
    scout_top = chosen.get("scout_top_name")
    if scout_top and scout_top == current and scout_top != recommended:
        opening = (
            f"Your choice, {current}, has the highest single score, but it is not the recommended {part} supplier. "
            f"That supplier is {recommended}."
        )
    else:
        opening = f"Your choice, {current}, is not the recommended {part} supplier. That supplier is {recommended}."
    sentences = [opening]
    local = _better_worse_sentence("On this material, your choice", supplier_rows)
    if local:
        sentences.append(local)
    chain = _chain_reason_sentence(chain_rows, current, recommended, current_eval, trial_eval)
    if chain:
        sentences.append(chain)
    elif not local:
        sentences.append("None of the listed properties differs enough to explain the change.")
    return " ".join(sentences)


def _chain_reason_sentence(
    chain_rows: list[dict],
    current: str,
    recommended: str,
    current_eval: dict | None,
    trial_eval: dict | None,
) -> str:
    helping = [row["label"] for row in chain_rows if row["tone"] == "helps"]
    hurting = [row["label"] for row in chain_rows if row["tone"] == "hurts"]
    current_risk = _risk_score(current_eval)
    next_risk = _risk_score(trial_eval)
    if current_risk is None or next_risk is None:
        return ""
    if next_risk < current_risk - 1e-4:
        if helping and hurting:
            return (
                f"On the chain, your choice is better on {_join(hurting)}, but the recommendation is better on {_join(helping)}, "
                "and that is why it was chosen."
            )
        if helping:
            return f"On the chain, the recommendation is better on {_join(helping)}, and that is why it was chosen."
        return "On the chain, this supplier is more stable, and that is why it was chosen."
    if next_risk > current_risk + 1e-4:
        return f"On this chain, {current} is more stable than {recommended}."
    current_cost = _chain_cost(current_eval)
    next_cost = _chain_cost(trial_eval)
    if current_cost is not None and next_cost is not None and next_cost < current_cost:
        return "On the chain, stability is the same. The lower cost breaks the tie."
    return "On the chain, stability is the same."


def _risk_score(evaluation: dict | None):
    if not evaluation or evaluation.get("error"):
        return None
    judge = evaluation.get("judge") or {}
    score = judge.get("risk_score_exact", judge.get("risk_score"))
    return None if score is None else float(score)


def _chain_cost(evaluation: dict | None):
    if not evaluation or evaluation.get("error"):
        return None
    cost = (evaluation.get("calculator") or {}).get("total_cost")
    return None if cost is None else float(cost)


def _better_worse_sentence(subject: str, rows: list[dict]) -> str:
    better = [row["label"] for row in rows if row["tone"] == "hurts"]
    worse = [row["label"] for row in rows if row["tone"] == "helps"]
    if better and worse:
        return f"{subject} is better on {_join(better)}, and worse on {_join(worse)}."
    if better:
        return f"{subject} is better on {_join(better)}."
    if worse:
        return f"{subject} is worse on {_join(worse)}."
    return ""


def _singular_subject(items: list[str]) -> bool:
    if len(items) != 1:
        return False
    label = items[0].lower()
    return not (label.endswith("s") and not label.endswith("ss"))


def _is_are(items: list[str]) -> str:
    return "is" if _singular_subject(items) else "are"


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
    items = _focus_items(model, scout_features, SCOUT_META)
    force_sentence = _focus_sentence(items, part_name)

    rules = _rule_matrix(matrix, labels, scout_features, SCOUT_META, "Recommended", "Not the usual recommendation", "suppliers")
    label_weight = {SCOUT_META[name]["label"]: weight for name, weight in _feature_weights(model, scout_features).items() if name in SCOUT_META}
    rules["columns"] = sorted(rules.get("columns") or [], key=lambda label: label_weight.get(label, 0.0), reverse=True)
    prototypes = _supplier_prototypes(frame, probs, scout_features, model)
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
        "usually makes the chain more stable",
        "usually makes the chain less stable",
    )
    items = _clarify_chain_forces(items, judge_model, matrix, judge_features)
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
    # Same 60/40 mix as evaluation.evaluate_bundle, so guide numbers match the dashboard.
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
    # Fixed seed keeps the global chain explanation identical between page loads.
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


def _focus_sentence(items: list[dict], subject: str) -> str:
    if not items:
        return f"No single property decides {subject}."
    return f"For {subject}, these properties move the result the most."


def _top_row_index(frame: pd.DataFrame, probs: np.ndarray) -> int:
    costs = frame["price"].to_numpy(dtype=float) if "price" in frame.columns else np.zeros(len(frame))
    return min(range(len(probs)), key=lambda index: (-float(probs[index]), float(costs[index]), index))


def _supplier_prototypes(frame: pd.DataFrame, probs: np.ndarray, features: list[str], model=None) -> list[dict]:
    matrix = frame[features].to_numpy(dtype=float)
    positive = _top_row_index(frame, probs)
    negative_pool = np.where(probs < 0.45)[0]
    if len(negative_pool) == 0:
        negative_pool = np.array([int(np.argmin(probs))])
    negative_pool = negative_pool[negative_pool != positive]
    if len(negative_pool) == 0:
        negative = int(np.argmin(probs))
    else:
        negative = _nearest_to_center(matrix, negative_pool)
    if negative == positive:
        negative = int(np.argmin(probs))

    borderline = None
    for idx in np.argsort(np.abs(probs - 0.5)):
        idx = int(idx)
        if idx not in {positive, negative}:
            borderline = idx
            break

    ordered = [key for key in _ordered_features(model, features) if key in SCOUT_META]
    specs = [
        (positive, "positive", "Positive case", "clear", "Likely recommendation"),
        (borderline, "borderline", "Borderline case", "close", "Close call"),
        (negative, "negative", "Negative case", "unlikely", "Unlikely recommendation"),
    ]
    cards = []
    for index, role, label, lamp, lamp_label in specs:
        if index is None:
            continue
        row = frame.iloc[index]
        sentence = _prototype_reason(role, row, frame, ordered)
        cards.append(_supplier_card(row, float(probs[index]), role, label, sentence, ordered, lamp, lamp_label))
    for card in cards:
        card.pop("_index", None)
    return cards


def _prototype_reason(role: str, row: pd.Series, frame: pd.DataFrame, ordered: list[str]) -> str:
    source = row.to_dict() if hasattr(row, "to_dict") else row
    favorable = []
    unfavorable = []
    for key in ordered:
        if key not in SCOUT_META or key not in frame.columns:
            continue
        value = _scout_value(source, key)
        median = pd.to_numeric(frame[key], errors="coerce").median()
        if _num(value) is None or _num(median) is None or not _noticeable(key, value, median):
            continue
        side = "lower" if _num(value) < _num(median) else "higher"
        good = side == "lower" if key in _LOWER_CARRIES_MORE else side == "higher"
        (favorable if good else unfavorable).append((SCOUT_META[key]["label"], side))
    favorable = favorable[:2]
    unfavorable = unfavorable[:2]
    strong = _versus_most(favorable)
    weak = _versus_most(unfavorable)
    if role == "positive":
        if strong and weak:
            return f"This is a likely recommendation because {strong}. {_matching_weight(favorable)}, even though {weak}."
        if strong:
            return f"This is a likely recommendation because {strong}. {_matching_weight(favorable)}."
        if weak:
            return f"This is a likely recommendation even though {weak}."
        return "This is a likely recommendation because the important properties together score highest for this material."
    if role == "borderline":
        if strong and weak:
            return f"This is a close call because {strong}, while {weak}. Those pull in opposite directions, so small differences can change the result."
        if strong:
            return f"This is a close call because {strong}. Small differences can still change the result."
        if weak:
            return f"This is a close call because {weak}. Small differences can still change the result."
        return "This is a close call because the important properties sit near the usual values. Small differences can change the result."
    if weak and strong:
        return f"This is an unlikely recommendation because {weak}. {_opposite_weight(unfavorable)}, even though {strong}."
    if weak:
        return f"This is an unlikely recommendation because {weak}. {_opposite_weight(unfavorable)}."
    if strong:
        return f"This is an unlikely recommendation even though {strong}."
    return "This is an unlikely recommendation because the important properties sit on the weak side for this material."


def _property_word(pairs: list[tuple[str, str]]) -> str:
    return "this property" if len(pairs) == 1 else "these properties"


def _matching_weight(pairs: list[tuple[str, str]]) -> str:
    sides = {side for _, side in pairs}
    target = _property_word(pairs)
    if sides == {"lower"}:
        return f"A lower value on {target} carries more weight"
    if sides == {"higher"}:
        return f"A higher value on {target} carries more weight"
    return "Those are the directions that carry more weight"


def _opposite_weight(pairs: list[tuple[str, str]]) -> str:
    sides = {side for _, side in pairs}
    target = _property_word(pairs)
    if sides == {"higher"}:
        return f"A lower value on {target} carries more weight"
    if sides == {"lower"}:
        return f"A higher value on {target} carries more weight"
    return "The opposite direction carries more weight"


def _versus_most(pairs: list[tuple[str, str]]) -> str:
    lower = [label for label, side in pairs if side == "lower"]
    higher = [label for label, side in pairs if side == "higher"]
    bits = []
    if lower:
        bits.append(f"{_join(lower)} {_is_are(lower)} lower than for most suppliers")
    if higher:
        bits.append(f"{_join(higher)} {_is_are(higher)} higher than for most suppliers")
    if len(bits) == 2:
        return f"{bits[0]}, and {bits[1]}"
    return bits[0] if bits else ""


def _supplier_card(row: pd.Series, probability: float, role: str, role_label: str, sentence: str, ordered: list[str] | None = None, lamp: str | None = None, lamp_label: str | None = None) -> dict:
    if lamp is None or lamp_label is None:
        lamp, lamp_label = _probability_lamp(probability)
    facts = []
    for key in ordered or ["reliability", "country_risk", "price", "lead_time_days", "co2_per_unit"]:
        source = row.to_dict() if hasattr(row, "to_dict") else row
        value = _scout_value(source, key)
        if _num(value) is None:
            continue
        facts.append({"label": SCOUT_META[key]["label"], "value": _format_feature(key, value, SCOUT_META)})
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
        cards.append(_chain_card(summaries[calmest], "typical", "Typical stable chain", "This is one of the calmer chains in this comparison."))
        others = [i for i in stable_idx if i != calmest]
        if others:
            mid = others[len(others) // 2]
            cards.append(_chain_card(summaries[mid], "typical", "Another stable chain", "This chain is also stable, and it uses a different supplier mix."))
    boundary = int(np.argmin(np.abs(risks - 0.45)))
    if all(id(summaries[boundary]) != id(card.get("_ref")) for card in cards):
        cards.append(_chain_card(summaries[boundary], "borderline", "Borderline chain", "This chain is near the line between stable and unsteady."))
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
        "subtitle": f"Stability {summary['stability']:.0f} %",
        "lamp": summary["lamp"],
        "lamp_label": summary["lamp_label"],
        "members": summary["members"],
        "facts": [{"label": "Stability", "value": f"{summary['stability']:.0f} %"}],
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
        bounds, order = _condition_bounds(conds)
        clauses = [_feature_clause(feature, bounds[feature], meta) for feature in order]
        clauses = [clause for clause in clauses if clause]
        if not clauses:
            continue
        for feature in order:
            label = meta[feature]["label"]
            if label not in columns:
                columns.append(label)
        share = support / total
        rows.append(
            {
                "outcome": positive_label if pred == 1 else negative_label,
                "tone": "helps" if pred == 1 else "hurts",
                "sentence": _rule_sentence(pred, share, clauses, positive_label, negative_label, unit_name),
                "cells": {meta[feature]["label"]: _feature_clause(feature, bounds[feature], meta) for feature in order},
                "coverage": round(share, 2),
                "coverage_label": _coverage_phrase(share, unit_name),
            }
        )
    if not rows:
        return {
            "sentence": "Most cases fall on the same side, so no extra pattern stands out.",
            "agreement": "",
            "columns": [],
            "rows": [],
        }
    return {
        "sentence": "",
        "agreement": f"Together, these patterns match the real result for about {agreement * 100:.0f} % of {unit_name}.",
        "columns": columns,
        "rows": rows,
    }


def _condition_bounds(conds: list[tuple]) -> tuple[dict, list]:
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
    return bounds, order[:3]


def _feature_clause(feature: str, bounds: dict, meta: dict) -> str:
    label = meta[feature]["label"]
    if meta[feature]["kind"] == "flag":
        # Tree splits on a 0/1 flag cut between 0 and 1, so only a lower bound means the flag is set.
        enabled = "min" in bounds and "max" not in bounds
        if label == "Mixed norms":
            return "standards are mixed" if enabled else "standards are shared"
        return f"{label} is {'yes' if enabled else 'no'}"
    low = bounds.get("min")
    high = bounds.get("max")
    if low is not None and high is not None:
        return f"{label} is more than {_format_feature(feature, low, meta)} and up to {_format_feature(feature, high, meta)}"
    if high is not None:
        return f"{label} is {_format_feature(feature, high, meta)} or less"
    if low is None:
        return ""
    return f"{label} is more than {_format_feature(feature, low, meta)}"


def _rule_sentence(pred: int, share: float, clauses: list[str], positive_label: str, negative_label: str, unit_name: str) -> str:
    outcome = positive_label if pred == 1 else negative_label
    outcome = outcome[0].lower() + outcome[1:]
    verb = "is" if int(round(share * 10)) == 1 else "are"
    return f"{_rule_frequency(share, unit_name)} {verb} {outcome} when {_join(clauses)}."


def _rule_frequency(share: float, unit_name: str) -> str:
    tenths = int(round(share * 10))
    if tenths <= 0:
        return f"Few {unit_name}"
    if tenths >= 10:
        return f"Almost all {unit_name}"
    return f"About {tenths} in 10 {unit_name}"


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


def _clarify_chain_forces(items: list[dict], model, matrix: np.ndarray, features: list[str]) -> list[dict]:
    index = {name: i for i, name in enumerate(features)}
    key_for_label = {meta["label"]: key for key, meta in JUDGE_META.items()}
    for item in items:
        key = key_for_label.get(item["label"])
        if key not in index:
            continue
        column = matrix[:, index[key]]
        if JUDGE_META[key]["kind"] == "flag":
            low, high = 0.0, 1.0
        else:
            low = float(np.quantile(column, 0.2))
            high = float(np.quantile(column, 0.8))
        phrases = _CHAIN_DIRECTION_PHRASE.get(key)
        if abs(high - low) < 1e-6:
            item["direction"] = "unclear"
            item["direction_label"] = phrases[2] if phrases else "This barely moves stability."
            continue
        low_matrix = matrix.copy()
        high_matrix = matrix.copy()
        low_matrix[:, index[key]] = low
        high_matrix[:, index[key]] = high
        gap = float(_displayed_risk_matrix(model, high_matrix, features).mean() - _displayed_risk_matrix(model, low_matrix, features).mean())
        # Below 2 risk points the direction is noise, so the text says it barely matters.
        if abs(gap) < 0.02:
            item["direction"] = "unclear"
            item["direction_label"] = phrases[2] if phrases else "This barely moves stability."
        elif gap < 0:
            item["direction"] = "supports"
            item["direction_label"] = phrases[0] if phrases else "A higher value is more stable."
        else:
            item["direction"] = "against"
            item["direction_label"] = phrases[1] if phrases else "A higher value is less stable."
    return items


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
            direction, direction_label = "unclear", "Does not point in one direction"
        else:
            direction, direction_label = _direction(mean_signed[idx], positive_means, negative_means)
        items.append(
            {
                "label": meta[features[idx]]["label"],
                "direction": direction,
                "direction_label": direction_label,
                "share": round(share, 3),
                "certainty": "steady",
                "certainty_label": "",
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
    return "unclear", "Does not move the result much"


def _certainty(median: float, iqr: float) -> tuple[str, str]:
    if iqr > max(0.04, abs(median)):
        return "unsteady", "Less certain for this case."
    return "steady", ""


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
    if noun == "stable outcome":
        return "These properties move a chain's stability the most."
    return f"For {subject}, these properties move the result the most."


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


def _noticeable(key: str, current, alternative, meta: dict | None = None) -> bool:
    spec = (meta or SCOUT_META)[key]
    return _noticeable_kind(spec["kind"], current, alternative)


def _noticeable_kind(kind: str, current, alternative) -> bool:
    a = _num(current)
    b = _num(alternative)
    if a is None or b is None:
        return current != alternative
    if kind == "ratio":
        return abs(a - b) >= 0.015
    if kind == "money":
        return abs(a - b) >= max(5.0, abs(a) * 0.01)
    if kind == "count":
        return abs(a - b) >= 1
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
        return f"{number * 100:.0f} %"
    if kind == "money":
        return f"{number:,.0f} €"
    if kind == "count":
        return f"{number:,.0f} pcs"
    if kind == "days":
        unit = "day" if round(number) == 1 else "days"
        return f"{number:.0f} {unit}"
    if kind == "kg":
        return f"{number:.1f} kg"
    if kind == "points":
        return f"{number:.1f} %"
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
        return f"{sign}{mag * 100:.0f} %"
    if kind == "money":
        return f"{sign}{mag:,.0f} €"
    if kind == "count":
        return f"{sign}{mag:,.0f} pcs"
    if kind == "days":
        unit = "day" if round(mag) == 1 else "days"
        return f"{sign}{mag:.0f} {unit}"
    if kind == "kg":
        return f"{sign}{mag:.1f} kg"
    if kind == "points":
        return f"{sign}{mag:.1f} %"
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


# Keeps the constant imports referenced for linters; feature lists are passed in by the caller.
_ = (SCOUT_FEATURES, JUDGE_FEATURES)
