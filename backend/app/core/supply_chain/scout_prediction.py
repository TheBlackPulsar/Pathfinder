from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.supply_chain.sklearn_compat import predict_proba as predict_proba_named


def predict_scout(
    df_instance: pd.DataFrame,
    scout_models: dict[int, object],
    scout_features: list[str],
    prepare_fn,
    is_compliant_fn,
) -> np.ndarray:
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

        # Nicht-compliant -> Score 0, unabhängig vom RF-Output
        modifier = 0.0 if not is_compliant_fn(row) else 1.0
        final_scores.append(float(prob * modifier))

    return np.array(final_scores)
