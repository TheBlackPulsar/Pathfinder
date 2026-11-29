"""Anchors rules that keep one model decision."""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd
from alibi.explainers import AnchorTabular

from app.core.supply_chain.runtime_cache import (
    anchor_explain,
    anchor_fit,
    file_mtime,
    load_prepared_frame,
    model_generation,
    remember,
    settings_mtime,
)

def _get_representative_background(data_path: str, model_type: str, part_id: int, prepare_scout_fn, n_samples: int = 200):
    prepared = load_prepared_frame(data_path, prepare_scout_fn)
    if prepared is None:
        return None
    token = (
        "anchor-sample",
        data_path,
        file_mtime(data_path),
        settings_mtime(),
        model_type,
        int(part_id),
        int(n_samples),
    )

    def sample():
        df = prepared
        if model_type == "scout":
            df_subset = df[df["part_id"] == int(part_id)]
            if df_subset.empty:
                df_subset = df
        else:
            df_subset = df

        if df_subset.empty:
            return None

        if len(df_subset) > n_samples:
            return df_subset.sample(n_samples, random_state=42)
        return df_subset

    return remember(token, sample)


def _format_anchor_response(explanation, prob):
    anchors = []
    raw_rules = explanation.anchor if hasattr(explanation, "anchor") else []
    rule_count = max(len(raw_rules), 1)
    for rule in raw_rules:
        match = re.match(r"^\s*(.+?)\s*(<=|>=|<|>|==|=|!=)\s*(.+?)\s*$", str(rule))
        anchors.append(
            {
                "rule": str(rule),
                "feature": match.group(1).strip() if match else str(rule).strip(),
                "condition": f"{match.group(2).strip()} {match.group(3).strip()}" if match else "active",
                "importance": round(1.0 / rule_count, 3),
            }
        )

    precision = explanation.precision if hasattr(explanation, "precision") else None
    coverage = explanation.coverage if hasattr(explanation, "coverage") else None

    return {
        "prediction": "Approved" if prob >= 0.5 else "Rejected",
        "prediction_label": int(prob >= 0.5),
        "confidence": round(prob, 4),
        "precision": round(float(precision), 4) if precision is not None else None,
        "coverage": round(float(coverage), 4) if coverage is not None else None,
        "anchors": anchors,
    }


def _anchor_fit_key(data_path: str, model_type: str, part_id: int) -> tuple:
    # The sample and the fit depend only on the dataset and the current model.
    # The explanation itself stays uncached because each call draws a new rule.
    return (
        "anchor-fit",
        model_generation(),
        model_type,
        int(part_id),
        file_mtime(data_path),
        settings_mtime(),
    )


def _fit_anchor_explainer(fit_key: tuple, predict_fn, features: list[str], data_values: np.ndarray):
    def build_fit():
        fitted = AnchorTabular(predict_fn, feature_names=features, dtype="float32")
        fitted.fit(data_values)
        return fitted

    return anchor_fit(fit_key, build_fit)


def get_anchor_explanation(
    input_df: pd.DataFrame,
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
    data_path: str,
    prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame],
    predict_scout_fn: Callable[[pd.DataFrame], np.ndarray],
):
    """Find an Anchors rule that keeps the model decision for one input.

    Args:
        input_df: One supplier (scout) or one judge feature row. Missing
            feature columns are filled with 0.0.
        model_type: ``"scout"`` or ``"judge"``.
        part_id: Part whose scout to use; ignored for the judge.
        scout_models: Scout models keyed by part id.
        judge_model: The judge model.
        scout_features: Feature order of the scouts.
        judge_features: Feature order of the judge.
        data_path: Supplier dataset used as the sampling background.
        prepare_scout_fn: Adds derived scout columns.
        predict_scout_fn: Compliance-aware scout scorer.

    Returns:
        The decision (Approved or Rejected at 0.5), its probability, the rule
        conditions, and the rule's precision and coverage.

    Raises:
        ValueError: If the model is missing or no background data is available.
    """
    features = list(scout_features) if model_type == "scout" else list(judge_features)

    if model_type == "scout":
        prepared_df = prepare_scout_fn(input_df.copy())
    else:
        prepared_df = input_df.copy()

    for feature in features:
        if feature not in prepared_df.columns:
            prepared_df[feature] = 0.0

    model = scout_models.get(int(part_id)) if model_type == "scout" else judge_model
    if model is None:
        raise ValueError(f"Model for {model_type} (Part {part_id}) could not be loaded.")

    bg_data = _get_representative_background(data_path, model_type, part_id, prepare_scout_fn, n_samples=2500)
    if bg_data is None or bg_data.empty:
        raise ValueError("Background data could not be generated.")

    min_vals = bg_data[features].values.min(axis=0)
    max_vals = bg_data[features].values.max(axis=0)

    def predict_fn(x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        # Anchors samples outside the observed range; the models were never trained there.
        x_clipped = np.clip(x, min_vals, max_vals)
        df_frame = pd.DataFrame(x_clipped, columns=features)

        if model_type == "scout":
            df_frame["part_id"] = int(part_id)
            probs = np.array(predict_scout_fn(df_frame), dtype=float).flatten()
            return (probs >= 0.5).astype(int)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df_frame)[:, 1]
            return (probs >= 0.5).astype(int)
        return np.array(model.predict(df_frame)).astype(int).flatten()

    data_values = bg_data[features].values.astype("float32")
    fit_key = _anchor_fit_key(data_path, model_type, part_id)
    explainer = _fit_anchor_explainer(fit_key, predict_fn, features, data_values)
    x_instance = prepared_df[features].values.astype("float32")
    exp = anchor_explain(fit_key, explainer, x_instance[0], 0.70)

    if model_type == "scout":
        temp_df = prepared_df[features].copy()
        temp_df["part_id"] = int(part_id)
        prob = np.array(predict_scout_fn(temp_df), dtype=float).flatten()[0]
        current_prob = float(prob)
    else:
        if hasattr(model, "predict_proba"):
            current_prob = float(model.predict_proba(prepared_df[features])[0][1])
        else:
            current_prob = float(model.predict(prepared_df[features])[0])

    return _format_anchor_response(exp, current_prob)
