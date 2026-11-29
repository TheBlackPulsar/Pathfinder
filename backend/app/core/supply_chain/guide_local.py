"""Plain-language explanation of the user's current chain."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.supply_chain.types import GuideLocalPayload, GuideLocalResult
from app.core.supply_chain.guide_format import (
    JUDGE_META,
    SCOUT_META,
    _LOWER_CARRIES_MORE,
    _feature_weights,
    _format_delta,
    _format_feature,
    _format_kind,
    _instance_vector,
    _join,
    _noticeable,
    _num,
    _ordered_features,
    _predict,
    _probability_lamp,
    _scout_matrix,
    _scout_value,
    _stability_points,
    _weight_phrase,
)

def explain_local(payload: GuideLocalPayload, evaluate_fn, prepare_fn, scout_models: dict, scout_features: list[str], data_path: str, judge_model=None, judge_features: list[str] | None = None) -> GuideLocalResult:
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

    # What-if and the weak-link text both rank the same shortlist; scoring twice would repeat the same probabilities.
    rank_cache = {}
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
        rank_cache,
    )
    weak_link = _weak_link_story(
        chain, candidates, part_ids, prepare_fn, scout_models, scout_features, reference, rank_cache
    )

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
            rank_cache,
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


def _weak_link_story(chain, candidates, part_ids, prepare_fn, scout_models, scout_features, reference, rank_cache) -> dict:
    parts = []
    for part_id in part_ids:
        model = scout_models.get(int(part_id))
        current = chain.get(part_id)
        recommended = reference.get(part_id)
        listed = [row for row in candidates.get(part_id, []) if isinstance(row, dict)]
        if model is None or current is None or recommended is None or not listed:
            continue
        ranked = _ranked_once(rank_cache, part_id, listed, model, prepare_fn, scout_features)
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


def _local_forces(supplier: dict, part_id: int, prepare_fn, scout_models: dict, scout_features: list[str], _data_path: str, shortlist: list | None = None, recommended: dict | None = None, rank_cache=None) -> dict:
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
        rank_cache,
        part_id,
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


def _shortlist_lamp(supplier: dict, probability: float, shortlist: list, model, prepare_fn, features: list[str], recommended_name: str | None = None, rank_cache=None, part_id: int | None = None) -> tuple[str, str]:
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
    ranked = _ranked_once(rank_cache if rank_cache is not None else {}, part_id if part_id is not None else id(listed), listed, model, prepare_fn, features)
    best_name = ranked[0]["name"] if ranked else None
    if best_name and best_name == name:
        return "clear", "Best option"
    return "close", "Likely recommendation"


def _ranked_once(cache, part_id, listed, model, prepare_fn, features: list[str]) -> list[dict]:
    if cache is None:
        cache = {}
    if part_id not in cache:
        if model is None or not listed:
            cache[part_id] = []
        else:
            cache[part_id] = _ranked_listed(listed, model, prepare_fn, features)
    return cache[part_id]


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


def _scout_counterfactual(chain, candidates, part_ids, prepare_fn, scout_models, scout_features, reference, evaluate_fn, current_eval, judge_model, judge_features, rank_cache) -> dict:
    choices = []
    for part_id in part_ids:
        model = scout_models.get(int(part_id))
        current = chain.get(part_id)
        recommended = reference.get(part_id)
        listed = [row for row in candidates.get(part_id, []) if isinstance(row, dict)]
        if model is None or current is None or recommended is None or not listed:
            continue
        ranked = _ranked_once(rank_cache, part_id, listed, model, prepare_fn, scout_features)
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
