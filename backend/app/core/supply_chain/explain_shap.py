"""SHAP values for one supplier or chain row."""

from __future__ import annotations

import threading
import weakref
from typing import Callable

import numpy as np
import pandas as pd
import shap

from app.core.supply_chain.runtime_cache import model_generation, remember_copy


# One explainer per live model. A background matrix would switch SHAP from
# path-dependent to interventional and change the numbers.
_explainers: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_explainer_locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_explainer_guard = threading.Lock()


def _explainer_for(model) -> tuple:
    with _explainer_guard:
        explainer = _explainers.get(model)
        lock = _explainer_locks.get(model)
        if explainer is None:
            explainer = shap.TreeExplainer(model)
            _explainers[model] = explainer
        if lock is None:
            lock = threading.Lock()
            _explainer_locks[model] = lock
        return explainer, lock


def _shap_for_row(model, features: list[str], x_numeric: pd.DataFrame) -> dict:
    explainer, lock = _explainer_for(model)
    with lock:
        # Floating-point drift in tree sums otherwise trips SHAP's additivity check and raises.
        shap_values = explainer.shap_values(x_numeric, check_additivity=False)

    # SHAP returns a per-class list or a 3-D array depending on the model and version.
    if isinstance(shap_values, list):
        actual_values = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        actual_values = shap_values[0, :, 1]
    else:
        actual_values = shap_values[0]

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)) and len(base_val) > 1:
        base_val = base_val[1]

    return {
        "base_value": float(base_val),
        "shap_values": [float(v) for v in actual_values.tolist()],
        "feature_names": features,
        "prediction_value": float(base_val + sum(actual_values)),
    }


def get_shap_values(
    input_df: pd.DataFrame,
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
    prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> dict:
    """Explain the first row of ``input_df`` with SHAP.

    Args:
        input_df: One supplier (scout) or one judge feature row. Missing
            feature columns are filled with 0.0.
        model_type: ``"scout"`` or ``"judge"``.
        part_id: Part whose scout to use; ignored for the judge.
        scout_models: Scout models keyed by part id.
        judge_model: The judge model.
        scout_features: Feature order of the scouts.
        judge_features: Feature order of the judge.
        prepare_scout_fn: Adds derived scout columns.

    Returns:
        ``base_value``, ``shap_values`` and ``feature_names`` for the positive
        class, plus ``prediction_value`` as their sum. Returns ``{"error": ...}``
        if the model is missing or the input is not numeric.
    """
    if model_type == "scout":
        model = scout_models.get(int(part_id))
        features = scout_features
        input_df = prepare_scout_fn(input_df.copy())
    else:
        model = judge_model
        features = judge_features

    if model is None:
        return {"error": f"Modell für {model_type} (ID {part_id}) nicht geladen"}

    for feat in features:
        if feat not in input_df.columns:
            input_df[feat] = 0.0

    try:
        x_numeric = input_df[features].astype(float)
    # Any conversion failure becomes an error payload so the UI can show it instead of a 500.
    except Exception as exc:
        return {"error": f"Datenkonvertierung fehlgeschlagen: {str(exc)}"}

    feature_key = tuple(float(value) for value in x_numeric.iloc[0].tolist())
    cache_key = ("shap", model_generation(), model_type, int(part_id), feature_key)
    return remember_copy(cache_key, lambda: _shap_for_row(model, features, x_numeric))
