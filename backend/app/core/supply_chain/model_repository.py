"""joblib load for judge + scout_model_{part_id}.pkl (+ legacy cwd/models)."""

from __future__ import annotations

import os

import joblib


class ModelRepository:
    def __init__(self, model_dir: str, judge_path: str):
        self.model_dir = model_dir
        self.judge_path = judge_path
        self.scout_models: dict[int, object] = {}
        self.judge_model = None

    def load_judge(self):
        self.judge_model = joblib.load(self.judge_path) if os.path.exists(self.judge_path) else None
        return self.judge_model

    def load_all_scouts(self) -> None:
        self.scout_models = {}

        if os.path.exists(self.model_dir):
            for file_name in os.listdir(self.model_dir):
                if file_name.startswith("scout_model_") and file_name.endswith(".pkl"):
                    part_id = int(file_name.split("_")[-1].split(".")[0])
                    self.scout_models[part_id] = joblib.load(os.path.join(self.model_dir, file_name))

        legacy_dir = "models"  # optional ./models when cwd is backend root
        if os.path.isdir(legacy_dir):
            for file_name in os.listdir(legacy_dir):
                if file_name.startswith("scout_model_") and file_name.endswith(".pkl"):
                    try:
                        part_id = int(file_name.split("_")[-1].split(".")[0])
                        self.scout_models[part_id] = joblib.load(os.path.join(legacy_dir, file_name))
                    except Exception as exc:  # noqa: BLE001
                        print(f"Fehler beim Laden von {file_name}: {exc}")
