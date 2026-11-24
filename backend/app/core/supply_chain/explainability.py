from __future__ import annotations

import os
import re
from typing import Callable

import numpy as np
import pandas as pd
import shap
from alibi.explainers import ALE, AnchorTabular
from sklearn.tree import DecisionTreeRegressor, export_text

from app.core.supply_chain.sklearn_compat import predict_proba as predict_proba_named


def get_feature_importance(model_type: str, part_id: int, scout_models: dict, judge_model, scout_features, judge_features):
    """Return the built-in feature importances of a scout or the judge.

    Args:
        model_type: ``"scout"`` or ``"judge"``.
        part_id: Part whose scout to use; ignored for the judge.
        scout_models: Scout models keyed by part id.
        judge_model: The judge model.
        scout_features: Feature order of the scouts.
        judge_features: Feature order of the judge.

    Returns:
        A dict feature name -> importance, or ``None`` if the model is missing.
        Judge importances are split counts, so they are normalized to sum to 1.
    """
    if model_type == "scout":
        model = scout_models.get(int(part_id))
        features = scout_features
    else:
        model = judge_model
        features = judge_features

    if model is None or not hasattr(model, "feature_importances_"):
        return None

    importances = model.feature_importances_

    if model_type == "judge":
        total_importance = importances.sum()
        if total_importance > 0:
            importances = importances / total_importance

    return dict(zip(features, importances))


def get_background_data(data_path: str, prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame]):
    """Load all supplier rows as numeric background data for scout explanations.

    Returns:
        The prepared dataset with only numeric columns, or ``None`` if the
        dataset file does not exist.
    """
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df = prepare_scout_fn(df)
        df_for_ale = df.copy()

        cols_to_drop = ["tech_stack", "part_type"]
        df_for_ale = df_for_ale.drop(columns=[c for c in cols_to_drop if c in df_for_ale.columns])

        df_for_ale = df_for_ale.select_dtypes(include=["number"])

        return df_for_ale
    return None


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
    if not os.path.exists(data_path):
        return None
    df_full = pd.read_csv(data_path)
    df_full = prepare_scout_fn(df_full)
    n_rows = len(df_full)
    if n_rows == 0:
        return None

    rng = np.random.default_rng(random_state)
    bs = min(bundle_size, n_rows)
    rows: list[dict] = []
    for _ in range(n_samples):
        idx = rng.choice(n_rows, size=bs, replace=n_rows < bs)
        sample_df = df_full.iloc[idx]
        try:
            feats = judge_bundle_features_fn(sample_df)
            rows.append({k: float(feats[k]) for k in judge_feature_names})
        except (KeyError, TypeError, ValueError):
            continue

    if not rows:
        return None
    return pd.DataFrame(rows)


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

    ale = ALE(predictor=predictor, feature_names=features)

    x_aligned = x_background[features]
    exp = ale.explain(x_aligned.values)

    if feature_name not in features:
        return {"error": f"Feature '{feature_name}' not found."}
    idx = features.index(feature_name)

    return {
        "type": "ale",
        "feature": feature_name,
        "ale_values": exp.ale_values[idx].tolist(),
        "feature_values": exp.feature_values[idx].tolist(),
    }


def _get_categorical_data(predictor, x: pd.DataFrame, feature_name: str):
    df_temp = x.copy()
    df_temp["prob"] = predictor(x.values)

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
        return _get_categorical_data(predictor, x_aligned, feature_name)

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


def get_shap_values(
    input_df: pd.DataFrame,
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
    prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame],
):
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

    explainer = shap.TreeExplainer(model)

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


def get_local_sensitivity_tree(
    input_df: pd.DataFrame,
    model_type: str,
    part_id: int,
    scout_models: dict,
    judge_model,
    scout_features: list[str],
    judge_features: list[str],
    prepare_scout_fn: Callable[[pd.DataFrame], pd.DataFrame],
    predict_scout_fn: Callable[[pd.DataFrame], np.ndarray],
):
    """Fit a depth-3 surrogate tree around one input and trace its path.

    Perturbs the input with 15 % relative noise, scores the samples with the
    real model and fits a regression tree to those scores.

    Args:
        input_df: One supplier (scout) or one judge feature row.
        model_type: ``"scout"`` or ``"judge"``.
        part_id: Part whose scout to use; ignored for the judge.
        scout_models: Scout models keyed by part id.
        judge_model: The judge model.
        scout_features: Feature order of the scouts.
        judge_features: Feature order of the judge.
        prepare_scout_fn: Adds derived scout columns.
        predict_scout_fn: Compliance-aware scout scorer.

    Returns:
        The tree as ``export_text`` lines, the splits on the path of this input,
        the real and surrogate prediction, the fit quality ``fidelity_r2`` and a
        ``status`` of trustworthy (R² > 0.7) or unstable. Returns
        ``{"error": ...}`` if the model is missing.
    """
    input_df = prepare_scout_fn(input_df.copy())

    if model_type == "scout":
        model = scout_models.get(int(part_id))
        features = scout_features
    else:
        model = judge_model
        features = judge_features

    if model is None:
        return {"error": f"Modell {model_type} (ID {part_id}) nicht geladen"}

    instance_values = input_df[features].values.astype(float).reshape(1, -1)

    noise = np.random.normal(0, 0.15, (1000, len(features))) * instance_values
    # All features are non-negative quantities, so negative samples would be impossible inputs.
    perturbed_data = np.clip(instance_values + noise, 0, None)
    perturbed_df = pd.DataFrame(perturbed_data, columns=features)

    if model_type == "scout":
        perturbed_df["part_id"] = int(part_id)
        predictions = predict_scout_fn(perturbed_df)
    else:
        if hasattr(model, "predict_proba"):
            predictions = model.predict_proba(perturbed_df)[:, 1]
        else:
            predictions = model.predict(perturbed_df)

    surrogate_tree = DecisionTreeRegressor(max_depth=3, random_state=42)
    surrogate_tree.fit(perturbed_data, predictions)

    fidelity_r2 = surrogate_tree.score(perturbed_data, predictions)

    node_indicator = surrogate_tree.decision_path(instance_values)
    node_index = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    active_path_rules = []
    active_path_splits: list[dict] = []
    for node_id in node_index:
        if surrogate_tree.tree_.children_left[node_id] != -1:
            feat_idx = surrogate_tree.tree_.feature[node_id]
            threshold = surrogate_tree.tree_.threshold[node_id]
            feat_name = features[feat_idx]
            val = instance_values[0, feat_idx]
            direction = "≤" if val <= threshold else ">"
            active_path_rules.append(f"{feat_name} ({val:.2f}) {direction} {threshold:.2f}")
            # sklearn sends ``<=`` to the left child; the frontend highlights the path with the same rule.
            went_left = bool(val <= threshold)
            active_path_splits.append(
                {
                    "feature": feat_name,
                    "threshold": float(threshold),
                    "went_left": went_left,
                }
            )

    tree_rules = export_text(surrogate_tree, feature_names=list(features))
    rules_list = [line.strip() for line in tree_rules.split("\n") if len(line.strip()) > 0]

    if model_type == "scout":
        current_prob = predict_scout_fn(input_df.iloc[[0]])[0]
    else:
        current_prob = (
            model.predict_proba(input_df[features])[0][1]
            if hasattr(model, "predict_proba")
            else model.predict(input_df[features])[0]
        )

    return {
        "logic_tree": rules_list,
        "fidelity_r2": round(float(fidelity_r2), 4),
        "active_path": active_path_rules,
        "active_path_splits": active_path_splits,
        "current_prediction": round(float(current_prob), 4),
        "surrogate_prediction": round(float(surrogate_tree.predict(instance_values)[0]), 4),
        "part_id": part_id,
        "status": "trustworthy" if fidelity_r2 > 0.7 else "unstable",
    }


def _get_representative_background(data_path: str, model_type: str, part_id: int, prepare_scout_fn, n_samples: int = 200):
    if not os.path.exists(data_path):
        return None

    df = pd.read_csv(data_path)
    df = prepare_scout_fn(df)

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

    explainer = AnchorTabular(predict_fn, feature_names=features, dtype="float32")
    data_values = bg_data[features].values.astype("float32")
    explainer.fit(data_values)

    x_instance = prepared_df[features].values.astype("float32")

    exp = explainer.explain(x_instance[0], threshold=0.70)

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
