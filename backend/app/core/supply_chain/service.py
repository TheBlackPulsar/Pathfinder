from __future__ import annotations

import os

import numpy as np
import pandas as pd

from app.core.supply_chain import compliance, costing, explainability, guide_explanations
from app.core.supply_chain.constants import JUDGE_FEATURES, SCOUT_FEATURES
from app.core.supply_chain import evaluation as evaluation_mod
from app.core.supply_chain.features import calculate_judge_features, prepare_scout_features
from app.core.supply_chain.model_repository import ModelRepository
from app.core.supply_chain.runtime_cache import bump_model_generation, clear_runtime_caches
from app.core.supply_chain.paths import supply_chain_paths
from app.core.supply_chain import scout_prediction
from app.core.supply_chain import training as training_mod
from app.core.supply_chain.types import (
    EvaluationResult,
    GuideGlobalResult,
    GuideLocalPayload,
    GuideLocalResult,
    OrderQuantityPieces,
    ProgressCallback,
    SupplierRow,
)


class SupplyChainAI:
    """Facade that binds the models, settings and dataset paths for the API.

    Loads all scout models and the judge model from disk on construction. Every
    public method delegates to a module function and fills in the shared state.
    """

    def __init__(self):
        self.paths = supply_chain_paths()
        self.settings_path = self.paths["settings_path"]
        self.data_path = self.paths["data_path"]

        self.scout_features = list(SCOUT_FEATURES)
        self.judge_features = list(JUDGE_FEATURES)

        os.makedirs(self.paths["model_dir"], exist_ok=True)

        self.repository = ModelRepository(self.paths["model_dir"], self.paths["judge_path"])
        self.repository.load_all_scouts()
        self.repository.load_judge()

    @property
    def scout_models(self) -> dict:
        """Loaded scout models keyed by part id."""
        return self.repository.scout_models

    @property
    def judge_model(self):
        """Loaded judge model, or ``None`` before the first training."""
        return self.repository.judge_model

    def _is_compliant_row(self, row):
        return compliance.is_compliant(row, self.settings_path)

    def _prepare_scout_features(self, df: pd.DataFrame) -> pd.DataFrame:
        return prepare_scout_features(df, self._is_compliant_row)

    def _get_quantity_for_part(self, part_id):
        return costing.get_quantity_for_part(part_id, self.settings_path)

    def _calculate_effective_costs(self, df: pd.DataFrame, order_quantity=None) -> float:
        return costing.calculate_effective_costs(df, order_quantity, self.settings_path)

    def _calculate_judge_features(self, df: pd.DataFrame, order_quantity=None) -> dict:
        return calculate_judge_features(df, order_quantity, self.settings_path, self._is_compliant_row)

    def _get_effective_rules(self, part_id: int) -> dict:
        return compliance.get_effective_rules(part_id, self.settings_path)

    def is_compliant(self, row) -> bool:
        """Return whether a supplier row passes the current compliance rules."""
        return compliance.is_compliant(row, self.settings_path)

    def predict_scout(self, df_instance: pd.DataFrame) -> np.ndarray:
        """Return scout probabilities for supplier rows; non-compliant rows score 0."""
        return scout_prediction.predict_scout(
            df_instance,
            self.repository.scout_models,
            self.scout_features,
            self._prepare_scout_features,
            self._is_compliant_row,
        )

    def train(self, csv_path: str, progress_callback: ProgressCallback | None = None) -> str:
        """Retrain all models from ``csv_path`` and swap them in.

        Args:
            csv_path: Supplier dataset to train on.
            progress_callback: Optional ``callback(percent, message)``.

        Returns:
            The status message from ``training.train_models``.
        """
        msg, judge_model, _scout_models = training_mod.train_models(
            csv_path,
            self.paths["model_dir"],
            self.paths["judge_path"],
            self.settings_path,
            self.repository.scout_models,
            progress_callback,
        )
        self.repository.judge_model = judge_model
        # Generation, not the model object's id, is what drops SHAP and guide caches.
        bump_model_generation()
        clear_runtime_caches()
        return msg

    def evaluate(self, suppliers_list: list[SupplierRow], order_quantity: OrderQuantityPieces = None) -> EvaluationResult:
        """Score one chain; see ``evaluation.evaluate_bundle`` for the result shape."""
        return evaluation_mod.evaluate_bundle(
            suppliers_list,
            order_quantity,
            self.settings_path,
            self.repository.judge_model,
            self.judge_features,
            lambda df, qty: costing.calculate_effective_costs(df, qty, self.settings_path),
            lambda df, qty: calculate_judge_features(df, qty, self.settings_path, self._is_compliant_row),
        )

    def optimize(
        self,
        candidates_map: dict[int, list[SupplierRow]],
        order_quantity: OrderQuantityPieces = None,
    ) -> EvaluationResult:
        """Find the most stable chain; see ``evaluation.optimize_candidates``."""
        return evaluation_mod.optimize_candidates(
            candidates_map,
            order_quantity,
            lambda suppliers, qty: self.evaluate(suppliers, qty),
        )

    def get_feature_importance(self, model_type: str = "scout", part_id: int = 1) -> dict[str, float] | None:
        """Return the feature importances of a scout (per part) or the judge."""
        return explainability.get_feature_importance(
            model_type,
            part_id,
            self.repository.scout_models,
            self.repository.judge_model,
            self.scout_features,
            self.judge_features,
        )

    def _get_background_data(self, model_type="scout", part_id=1):
        # part_id is unused but kept so every explanation helper shares one call signature.
        if model_type == "judge":
            return explainability.get_judge_background_data(
                self.data_path,
                self._prepare_scout_features,
                lambda df: self._calculate_judge_features(df, None),
                self.judge_features,
            )
        return explainability.get_background_data(self.data_path, self._prepare_scout_features)

    def get_feature_effect_data(self, x_background, feature_name, model_type, part_id):
        """Return how the model output changes across the range of one feature."""
        return explainability.get_feature_effect_data(
            x_background,
            feature_name,
            model_type,
            part_id,
            self.repository.scout_models,
            self.repository.judge_model,
            self.scout_features,
            self.judge_features,
        )

    def get_analysis_data(self, x_background, feature_name, model_type, part_id):
        """Alias of ``get_feature_effect_data`` kept for older callers."""
        return self.get_feature_effect_data(x_background, feature_name, model_type, part_id)

    def get_shap_values(self, input_df: pd.DataFrame, model_type="scout", part_id=1):
        """Return SHAP contributions for one supplier (scout) or one chain (judge)."""
        return explainability.get_shap_values(
            input_df,
            model_type,
            part_id,
            self.repository.scout_models,
            self.repository.judge_model,
            self.scout_features,
            self.judge_features,
            self._prepare_scout_features,
        )

    def get_local_sensitivity_tree(self, input_df: pd.DataFrame, model_type="scout", part_id=1):
        """Return a surrogate decision tree around one input and its active path."""
        return explainability.get_local_sensitivity_tree(
            input_df,
            model_type,
            part_id,
            self.repository.scout_models,
            self.repository.judge_model,
            self.scout_features,
            self.judge_features,
            self._prepare_scout_features,
            self.predict_scout,
        )

    def guide_local(self, payload: GuideLocalPayload) -> GuideLocalResult:
        """Explain the user's current chain for the My Chain page."""
        return guide_explanations.explain_local(
            payload,
            self.evaluate,
            self._prepare_scout_features,
            self.repository.scout_models,
            self.scout_features,
            self.data_path,
            self.repository.judge_model,
            self.judge_features,
        )

    def guide_global(self, scope: str = "part", part_id: int = 1) -> GuideGlobalResult:
        """Explain how one part or the full chain is usually judged (Decision Patterns)."""
        return guide_explanations.explain_global(
            scope,
            part_id,
            self._prepare_scout_features,
            lambda df: self._calculate_judge_features(df, None),
            self.repository.scout_models,
            self.repository.judge_model,
            self.scout_features,
            self.judge_features,
            self.data_path,
            self._is_compliant_row,
        )

    def get_anchor_explanation(self, input_df: pd.DataFrame, model_type="scout", part_id=1):
        """Return an Anchors rule that locks in the model decision for one input."""
        return explainability.get_anchor_explanation(
            input_df,
            model_type,
            part_id,
            self.repository.scout_models,
            self.repository.judge_model,
            self.scout_features,
            self.judge_features,
            self.data_path,
            self._prepare_scout_features,
            self.predict_scout,
        )
