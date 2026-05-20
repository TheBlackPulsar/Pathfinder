from __future__ import annotations

import numpy as np
import pandas as pd


def predict_proba(model, X, *, fallback_columns: list[str] | None = None):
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

    # RF wurde mit benannten Spalten trainiert — ndarray allein reicht sklearn nicht
    if cols is not None and arr.shape[1] == len(cols):
        frame = pd.DataFrame(arr, columns=cols)
        return model.predict_proba(frame)

    return model.predict_proba(arr)
