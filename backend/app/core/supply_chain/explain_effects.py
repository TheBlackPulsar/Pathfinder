"""Background samples and feature-effect curves."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from alibi.explainers import ALE

from app.core.supply_chain.runtime_cache import (
    file_mtime,
    load_prepared_frame,
    model_generation,
    remember,
    settings_mtime,
)
from app.core.supply_chain.sklearn_compat import predict_proba as predict_proba_named

def _numeric_background(prepared: pd.DataFrame) -> pd.DataFrame:
    frame = prepared.copy()
    text_columns = ["tech_stack", "part_type"]
    frame = frame.drop(columns=[column for column in text_columns if column in frame.columns])
    return frame.select_dtypes(include=["number"])


def get_background_data(
    data_path: str,
    prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame | None:
    """Load all supplier rows as numeric background data for scout explanations.

    Returns:
        The prepared dataset with only numeric columns, or ``None`` if the
        dataset file does not exist. Repeated calls reuse the frame.
    """
    prepared = load_prepared_frame(data_path, prepare_scout_fn)
    if prepared is None:
        return None
    token = ("scout-bg", data_path, file_mtime(data_path), settings_mtime())
    return remember(token, lambda: _numeric_background(prepared))


def _sample_judge_background(
    prepared: pd.DataFrame,
    judge_bundle_features_fn: Callable[[pd.DataFrame], dict],
    judge_feature_names: list[str],
    n_samples: int,
    bundle_size: int,
    random_state: int,
) -> pd.DataFrame | None:
    n_rows = len(prepared)
    rng = np.random.default_rng(random_state)
    draw_size = min(bundle_size, n_rows)
    rows: list[dict] = []
    for _ in range(n_samples):
        idx = rng.choice(n_rows, size=draw_size, replace=n_rows < draw_size)
        sample_df = prepared.iloc[idx]
        try:
            feats = judge_bundle_features_fn(sample_df)
            rows.append({name: float(feats[name]) for name in judge_feature_names})
        except (KeyError, TypeError, ValueError):
            continue
    if not rows:
        return None
    return pd.DataFrame(rows)


def get_judge_background_data(
    data_path: str,
    prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame],
    judge_bundle_features_fn: Callable[[pd.DataFrame], dict],
    judge_feature_names: list[str],
    n_samples: int = 600,
    bundle_size: int = 15,
    random_state: int = 42,
) -> pd.DataFrame | None:
    """Build judge background data from random supplier bundles.

    The judge works on chain aggregates, not single suppliers, so each
    background row is the judge feature vector of ``bundle_size`` random rows.

    Args:
        data_path: Supplier dataset.
        prepare_scout_fn: Adds derived scout columns.
        judge_bundle_features_fn: ``fn(df)`` returning judge features for a bundle.
        judge_feature_names: Column order of the result.
        n_samples: Number of bundles to draw.
        bundle_size: Suppliers per bundle; capped at the dataset size.
        random_state: Seed so repeated calls give the same background.

    Returns:
        A DataFrame with one row per valid bundle, or ``None`` if the dataset is
        missing, empty, or no bundle could be built.
    """
    prepared = load_prepared_frame(data_path, prepare_scout_fn)
    if prepared is None or len(prepared) == 0:
        return None
    token = (
        "judge-bg",
        data_path,
        file_mtime(data_path),
        settings_mtime(),
        int(n_samples),
        int(bundle_size),
        int(random_state),
    )

    return remember(
        token,
        lambda: _sample_judge_background(
            prepared,
            judge_bundle_features_fn,
            judge_feature_names,
            n_samples,
            bundle_size,
            random_state,
        ),
    )


def _predictor_for_effects(
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
):
    if model_type == "scout":
        model = scout_models.get(int(part_id))
        fallback_cols = scout_features
    else:
        model = judge_model
        fallback_cols = judge_features

    def stable_predictor(x):
        probs = predict_proba_named(model, x, fallback_columns=fallback_cols)
        return probs[:, 1]

    return stable_predictor


def _get_ale_data(
    x_background: pd.DataFrame,
    feature_name: str,
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
):
    features = scout_features if model_type == "scout" else judge_features
    predictor = _predictor_for_effects(
        model_type, part_id, scout_models, judge_model, scout_features, judge_features
    )
    x_aligned = x_background[features]
    # One explain() covers every feature; later requests for this model only slice it.
    bundle = remember(
        ("ale", model_generation(), model_type, int(part_id), _frame_stamp(x_aligned)),
        lambda: _explain_all_features(predictor, features, x_aligned),
    )

    if feature_name not in features:
        return {"error": f"Feature '{feature_name}' not found."}
    idx = features.index(feature_name)

    return {
        "type": "ale",
        "feature": feature_name,
        "ale_values": bundle["ale_values"][idx],
        "feature_values": bundle["feature_values"][idx],
    }


def _explain_all_features(predictor, features: list[str], x_aligned: pd.DataFrame) -> dict:
    ale = ALE(predictor=predictor, feature_names=features)
    exp = ale.explain(x_aligned.values)
    return {
        "ale_values": [column.tolist() for column in exp.ale_values],
        "feature_values": [column.tolist() for column in exp.feature_values],
    }


def _frame_stamp(frame: pd.DataFrame) -> tuple:
    numeric = frame.to_numpy(dtype=float, copy=False)
    total = float(np.nansum(numeric)) if numeric.size else 0.0
    return (frame.shape, round(total, 5))


def _get_categorical_data(predictor, x: pd.DataFrame, feature_name: str, cache_key: tuple):
    probabilities = remember(cache_key, lambda: predictor(x.values))
    df_temp = x.copy()
    df_temp["prob"] = probabilities

    stats = df_temp.groupby(feature_name)["prob"].mean().reset_index()
    return {
        "type": "categorical",
        "feature": feature_name,
        "categories": stats[feature_name].tolist(),
        "mean_probs": stats["prob"].tolist(),
    }


def get_feature_effect_data(
    x_background: pd.DataFrame,
    feature_name: str,
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
):
    """Describe how one feature moves the model output across its range.

    Args:
        x_background: Background rows containing the model's feature columns.
        feature_name: Feature to analyse.
        model_type: ``"scout"`` or ``"judge"``.
        part_id: Part whose scout to use; ignored for the judge.
        scout_models: Scout models keyed by part id.
        judge_model: The judge model.
        scout_features: Feature order of the scouts.
        judge_features: Feature order of the judge.

    Returns:
        ``{"type": "categorical", ...}`` with mean probabilities per value for
        features with at most 15 distinct values, otherwise ``{"type": "ale", ...}``
        with accumulated local effects. Contains ``error`` if the feature is unknown.
    """
    features = scout_features if model_type == "scout" else judge_features
    predictor = _predictor_for_effects(
        model_type, part_id, scout_models, judge_model, scout_features, judge_features
    )
    x_aligned = x_background[features]

    # ALE needs a continuous axis; with few distinct values per-value means are clearer and stable.
    unique_vals = x_aligned[feature_name].nunique()

    if unique_vals <= 15:
        return _get_categorical_data(
            predictor,
            x_aligned,
            feature_name,
            ("effect-probs", model_generation(), model_type, int(part_id), _frame_stamp(x_aligned)),
        )

    return _get_ale_data(
        x_background,
        feature_name,
        model_type,
        part_id,
        scout_models,
        judge_model,
        scout_features,
        judge_features,
    )
