from __future__ import annotations

import multiprocessing
import os
from typing import cast

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from tqdm import tqdm

from app.core.supply_chain import compliance
from app.core.supply_chain.constants import JUDGE_FEATURES, SCOUT_FEATURES
from app.core.supply_chain.features import calculate_judge_features, prepare_scout_features


def _prepare_main_dataset(csv_path: str, settings_path: str) -> pd.DataFrame:
    df_main = pd.read_csv(csv_path)

    def _is_compliant(row):
        return compliance.is_compliant(row, settings_path)

    return prepare_scout_features(df_main, _is_compliant)


def _generate_expert_dataset(
    df_full: pd.DataFrame,
    iterations: int,
    settings_path: str,
    progress_callback=None,
    progress_start: int = 0,
    progress_end: int = 100,
) -> pd.DataFrame:
    def _progress(percent, message):
        if progress_callback:
            progress_callback(int(percent), message)

    def _judge_feats(sample_df: pd.DataFrame):
        return calculate_judge_features(sample_df, None, settings_path, lambda row: compliance.is_compliant(row, settings_path))

    n_rows = len(df_full)
    expert_rows = []
    margin = 0.05

    # The offset recentres the raw scores around 0.5 so both label classes stay balanced over time.

    score_history = []
    moving_offset = 0.0

    total_batches = max(iterations // 10, 1)
    for iteration in tqdm(range(iterations // 10), desc="Training Judge-Modell", unit="batch"):
        indices = np.random.choice(n_rows, size=(10, 15))
        batch_scores = []

        for i in range(10):
            sample_df = df_full.iloc[indices[i]]
            feats = _judge_feats(sample_df)

            feats["reliability_mod"] = feats["avg_reliability"] * (0.5 if feats["tech_diversity"] < 0.5 else 1.0)
            # The penalty is subtracted from a risk score, so the judge learns that mixed norms lower risk.
            # The guide pages measure this direction instead of assuming it; keep both in sync.
            norm_penalty = 0.4 if feats["norm_mismatch"] > 0 else 0.0

            raw_score = (
                feats["max_country_risk"] * 0.25
                + feats["total_cost_norm"] * 0.2
                + ((1 - feats["reliability_mod"]) * 0.2)
                + (feats["avg_co2_impact"] * 0.2)
                - norm_penalty
            )
            batch_scores.append(raw_score)

        batch_mean = np.mean(batch_scores)
        score_history.append(batch_mean)
        moving_offset = np.mean(score_history[-20:]) - 0.5

        for i in range(10):
            feats = _judge_feats(df_full.iloc[indices[i]])
            feats["reliability_mod"] = feats["avg_reliability"] * (0.5 if feats["tech_diversity"] < 0.5 else 1.0)
            norm_penalty = 0.4 if feats["norm_mismatch"] > 0 else 0.0

            f_raw_score = (
                feats["max_country_risk"] * 0.25
                + feats["total_cost_norm"] * 0.2
                + ((1 - feats["reliability_mod"]) * 0.2)
                + (feats["avg_co2_impact"] * 0.2)
                - norm_penalty
            )

            final_score = f_raw_score - moving_offset
            noisy_score = final_score + np.random.normal(0, 0.16)

            # Samples right at the decision line get random labels from the noise; dropping them
            # keeps the judge labels stable.
            if abs(noisy_score - 0.5) < margin:
                continue

            target = 1 if final_score > 0.5 else 0
            expert_rows.append({**feats, "target": target})

        pct = progress_start + int(((iteration + 1) / total_batches) * (progress_end - progress_start))
        _progress(pct, f"Building judge dataset batch {iteration + 1}/{total_batches}")

    return pd.DataFrame(expert_rows)


def train_models(
    csv_path: str,
    model_dir: str,
    judge_path: str,
    settings_path: str,
    scout_models_container: dict,
    progress_callback=None,
) -> tuple[str, object, dict]:
    """Train one scout model per part and the global judge model.

    Pickles every scout as ``scout_model_<part_id>.pkl``, the judge at
    ``judge_path`` and the confusion matrices as ``metrics.pkl``.

    Args:
        csv_path: Supplier dataset.
        model_dir: Output directory for the scout pickles and ``metrics.pkl``.
        judge_path: Output path for the judge pickle.
        settings_path: Path to ``settings.yaml``; compliance rules shape the labels.
        scout_models_container: Dict that is cleared and refilled in place with
            the new scouts, so callers holding a reference see the update.
        progress_callback: Optional ``callback(percent, message)`` for the UI.

    Returns:
        A status message, the fitted judge model, and the scout dict.
    """

    def _progress(percent, message):
        if progress_callback:
            progress_callback(int(percent), message)

    _progress(2, "Loading training dataset")
    print("\n--- Starte KI-Training Pipeline (Per Part-ID) ---")
    print("\n--- Schritt 1/2: Lokales Scout Training... ---")

    df_main = _prepare_main_dataset(csv_path, settings_path)
    unique_parts = df_main["part_id"].unique()
    total_parts = max(len(unique_parts), 1)

    def _norm_smaller_is_better(value, min_val, max_val):
        if max_val <= min_val:
            return 0.0
        scaled = (float(value) - min_val) / (max_val - min_val)
        return float(np.clip(1.0 - scaled, 0.0, 1.0))

    def _norm_bigger_is_better(value, min_val, max_val):
        if max_val <= min_val:
            return 0.0
        scaled = (float(value) - min_val) / (max_val - min_val)
        return float(np.clip(scaled, 0.0, 1.0))

    def calculate_scout_label(row):
        if not compliance.is_compliant(row, settings_path):
            return 0

        # These directions define what the scout learns; _LOWER_CARRIES_MORE in
        # guide_explanations.py must list the same lower-is-better features.
        preference_score = np.mean(
            [
                _norm_smaller_is_better(row.get("co2_per_unit", 50), 2, 50),
                _norm_smaller_is_better(row.get("country_risk", 1), 0, 1),
                _norm_smaller_is_better(row.get("reliability", 1), 0, 1),
                _norm_smaller_is_better(row.get("discount_threshold", 5000), 500, 5000),
                _norm_smaller_is_better(row.get("lead_time_days", 60), 3, 60),
                _norm_smaller_is_better(row.get("price", 1000), 50, 1000),
                _norm_smaller_is_better(row.get("tech_stack_score", 1.0), 0.1, 1.0),
                _norm_bigger_is_better(row.get("discount_percent", 0.02), 0.02, 0.15),
            ]
        )

        return 1 if preference_score >= 0.55 else 0

    scout_models_container.clear()
    scout_matrices = {}

    _progress(8, "Training scout models")
    for idx, p_id in enumerate(tqdm(unique_parts, desc="\nTraining Scout-Modelle", unit="part")):
        df_part = df_main[df_main["part_id"] == p_id].copy()
        df_part["is_good_supplier"] = df_part.apply(calculate_scout_label, axis=1)

        # Uniform synthetic rows cover the whole feature range, so the forest does not only
        # learn the narrow distribution of the generated dataset.
        balanced_data = []
        for _ in range(2000):
            res = {
                "part_id": p_id,
                "price": np.random.uniform(200, 900),
                "reliability": np.random.uniform(0.3, 1.0),
                "lead_time_days": np.random.uniform(5, 40),
                "country_risk": np.random.uniform(0.0, 0.9),
                "co2_per_unit": np.random.uniform(5, 45),
                "tech_stack_score": np.random.uniform(0.1, 1.0),
                "norm_system": np.random.choice(["ISO_Metric", "ANSI_Imperial"], p=[0.7, 0.3]),
                "discount_threshold": np.random.choice([500, 1000, 1500, 2500, 5000]),
                "discount_percent": np.random.uniform(0.02, 0.15),
            }
            res["is_good_supplier"] = calculate_scout_label(res)
            balanced_data.append(res)

        df_balanced = pd.DataFrame(balanced_data)
        df_scout_final = pd.concat([df_part, df_balanced], ignore_index=True)

        x_s = df_scout_final[SCOUT_FEATURES]
        y_s = df_scout_final["is_good_supplier"]

        model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)

        cv_scores = cross_val_score(model, x_s, y_s, cv=3, scoring="f1")

        x_train_s, x_test_s, y_train_s, y_test_s = train_test_split(x_s, y_s, test_size=0.2, random_state=42)
        model.fit(x_train_s, y_train_s)

        print(f"\nPart {p_id} | CV-F1-Score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

        model_filename = os.path.join(model_dir, f"scout_model_{p_id}.pkl")
        joblib.dump(model, model_filename)
        scout_models_container[int(p_id)] = model

        scout_pred = cast(np.ndarray, model.predict(x_test_s))
        cm = confusion_matrix(y_test_s, scout_pred).tolist()
        scout_matrices[int(p_id)] = cm
        _progress(8 + int(((idx + 1) / total_parts) * 58), f"Scout model trained for part {int(p_id)}")

    _progress(68, "Generating judge training dataset")
    print("\n--- Schritt 2/2: Globales Judge Training... ---\n")
    expert_df = _generate_expert_dataset(
        df_main,
        iterations=5000,
        settings_path=settings_path,
        progress_callback=_progress,
        progress_start=68,
        progress_end=86,
    )

    balance = expert_df["target"].value_counts(normalize=True)
    print("\n--- Klassen-Verteilung im Judge-Training ---")
    print(balance)
    if balance.get(0, 0) < 0.3 or balance.get(1, 0) < 0.3:
        print("\nWARNUNG: Klassen-Ungleichgewicht! Das Modell könnte bias-anfällig sein.")

    x_j = expert_df[JUDGE_FEATURES]
    y_j = expert_df["target"]

    judge_model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=10,
        num_leaves=64,
        random_state=42,
        verbose=-1,
        n_jobs=multiprocessing.cpu_count(),
        is_unbalance=True,
        reg_lambda=0.5,
    )

    x_train_j, x_test_j, y_train_j, y_test_j = train_test_split(x_j, y_j, test_size=0.2, random_state=42)
    judge_model.fit(x_train_j, y_train_j)
    _progress(92, "Fitting judge model")

    cv_scores = cross_val_score(cast(BaseEstimator, judge_model), x_j, y_j, cv=5, scoring="accuracy")
    _progress(96, "Evaluating model cross-validation")

    print(f"\nScores der 5 Folds: {np.round(cv_scores, 3)}")
    print(f"\nDurchschnittliche Accuracy: {cv_scores.mean():.2%}")
    print(f"\nStandardabweichung: {cv_scores.std():.3f}")

    joblib.dump(judge_model, judge_path)
    judge_pred = cast(np.ndarray, judge_model.predict(x_test_j))
    judge_cm = confusion_matrix(y_test_j, judge_pred).tolist()

    metrics_to_save = {"scout": scout_matrices, "judge": judge_cm}
    joblib.dump(metrics_to_save, os.path.join(model_dir, "metrics.pkl"))
    _progress(100, "Training completed")

    msg = f"{len(unique_parts)} Scout-Modelle & Judge erfolgreich trainiert."
    return msg, judge_model, scout_models_container
