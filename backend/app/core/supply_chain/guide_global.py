"""Decision Patterns: drivers, rules and typical cases."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from app.core.supply_chain.runtime_cache import model_generation, settings_mtime

from app.core.supply_chain.types import GuideGlobalResult
from app.core.supply_chain.guide_format import (
    JUDGE_META,
    SCOUT_META,
    _CACHE_LOCK,
    _CHAIN_DIRECTION_PHRASE,
    _GLOBAL_CACHE,
    _LOWER_CARRIES_MORE,
    _cache_token,
    _displayed_risk,
    _displayed_risk_matrix,
    _feature_weights,
    _format_feature,
    _join,
    _load_prepared,
    _noticeable,
    _num,
    _ordered_features,
    _place,
    _predict,
    _probability_lamp,
    _scout_matrix,
    _scout_value,
    _weight_phrase,
)

def explain_global(scope: str, part_id: int, prepare_fn, judge_features_fn, scout_models: dict, judge_model, scout_features: list[str], judge_features: list[str], data_path: str, is_compliant_fn) -> GuideGlobalResult:
    """Build the Decision Patterns content for one part or for full chains.

    Results are cached in memory per dataset version, settings version, scope
    and training generation. Chain scope ignores the part id. A settings save
    or a retrain drops the previous chain text.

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
    # CSV mtime misses a settings save, and a freed model can reuse id(), so the key
    # also watches the settings file and the training generation. Chain text ignores part_id.
    token = _cache_token(data_path)
    part_key = 0 if scope == "chain" else int(part_id)
    key = (token, settings_mtime(), model_generation(), scope, part_key)
    with _CACHE_LOCK:
        cached = _GLOBAL_CACHE.get(key)
    if cached is not None:
        return copy.deepcopy(cached)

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

    stored = copy.deepcopy(result)
    with _CACHE_LOCK:
        _GLOBAL_CACHE[key] = stored
    return copy.deepcopy(stored)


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


def _spread_indices(values: np.ndarray, count: int) -> np.ndarray:
    order = np.argsort(values)
    if len(order) <= count:
        return order
    picks = np.linspace(0, len(order) - 1, count).astype(int)
    return order[picks]
