from __future__ import annotations

import numpy as np
import pandas as pd


def predict_proba(model, X, *, fallback_columns: list[str] | None = None):
    """Call ``model.predict_proba`` with the column names the model was fitted on.

    Args:
        model: A fitted scikit-learn or LightGBM classifier.
        X: A DataFrame, a 2-D array, or a single 1-D feature vector.
        fallback_columns: Column names to use when the model does not expose
            ``feature_names_in_``.

    Returns:
        The class probability array returned by the model, one row per sample.

    Edge cases:
        A DataFrame is reordered to the fitted column order. An array is only
        wrapped in a named DataFrame when its width matches the known columns;
        otherwise it is passed through unchanged.
    """
    if isinstance(X, pd.DataFrame):
        names = getattr(model, "feature_names_in_", None)
        if names is not None:
            cols = list(names)
            return model.predict_proba(X[cols])
        return model.predict_proba(X)

    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    names = getattr(model, "feature_names_in_", None)
    cols = list(names) if names is not None else fallback_columns

    # Models fitted on named columns warn or misalign when given a bare ndarray.
    if cols is not None and arr.shape[1] == len(cols):
        frame = pd.DataFrame(arr, columns=cols)
        return model.predict_proba(frame)

    return model.predict_proba(arr)
