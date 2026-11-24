from __future__ import annotations

import numpy as np
import pandas as pd

from typing import Callable

from app.core.supply_chain.sklearn_compat import predict_proba as predict_proba_named


def predict_scout(
    df_instance: pd.DataFrame,
    scout_models: dict[int, object],
    scout_features: list[str],
    prepare_fn: Callable[[pd.DataFrame], pd.DataFrame],
    is_compliant_fn: Callable[..., bool],
) -> np.ndarray:
    """Score supplier rows with the scout model of their part.

    Args:
        df_instance: Supplier rows to score.
        scout_models: Fitted scout models keyed by part id.
        scout_features: Feature columns the scout models expect.
        prepare_fn: Adds derived scout columns such as ``tech_stack_score``.
        is_compliant_fn: Returns whether a prepared row passes compliance.

    Returns:
        One probability per row that the supplier is a good choice. Rows of a
        part without its own model fall back to the model of part 1; rows that
        fail compliance score 0.
    """
    final_scores = []
    df_prepared = prepare_fn(df_instance)

    for _, row in df_prepared.iterrows():
        part_id = int(row.get("part_id", 1))

        model = scout_models.get(part_id, scout_models.get(1))

        if model is not None:
            feat_df = pd.DataFrame([row[scout_features]], columns=scout_features)
            prob = predict_proba_named(model, feat_df, fallback_columns=scout_features)[0, 1]
        else:
            prob = 0.0

        # Compliance is a hard gate: a non-compliant supplier must never outrank a compliant one.
        modifier = 0.0 if not is_compliant_fn(row) else 1.0
        final_scores.append(float(prob * modifier))

    return np.array(final_scores)
