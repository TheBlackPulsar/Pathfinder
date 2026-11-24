"""Feature importances of a scout or the judge."""

from __future__ import annotations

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
