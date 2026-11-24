"""Shared labels, risk math and formatting for the guide pages."""

from __future__ import annotations

import os
import threading

import numpy as np
import pandas as pd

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


def _cache_token(data_path: str) -> float:
    try:
        return os.path.getmtime(data_path)
    except OSError:
        return 0.0


def _stability_points(evaluation: dict) -> float:
    risk = float(evaluation.get("judge", {}).get("risk_score") or 0.0)
    return round((1.0 - risk) * 100.0, 1)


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


def _probability_lamp(probability: float) -> tuple[str, str]:
    if probability >= 0.62:
        return "clear", "Likely recommendation"
    if probability >= 0.45:
        return "close", "Close call"
    return "unlikely", "Unlikely recommendation"


def _scout_value(row: dict, key: str):
    if row.get(key) is not None:
        return row.get(key)
    if key == "tech_stack_score":
        from app.core.supply_chain.constants import TECH_STACK_SCORE_MAP

        return TECH_STACK_SCORE_MAP.get(row.get("tech_stack"))
    return None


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
