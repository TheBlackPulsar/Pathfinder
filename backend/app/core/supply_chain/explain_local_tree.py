"""Local surrogate tree around one input."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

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
