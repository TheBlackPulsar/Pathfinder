from __future__ import annotations

import os

import joblib


class ModelRepository:
    """Load and hold the fitted scout and judge models from disk.

    Attributes:
        model_dir: Directory that contains ``scout_model_<part_id>.pkl`` files.
        judge_path: Path to the pickled judge model.
        scout_models: Loaded scout models keyed by part id.
        judge_model: Loaded judge model, or ``None`` if none exists yet.
    """

    def __init__(self, model_dir: str, judge_path: str):
        self.model_dir = model_dir
        self.judge_path = judge_path
        self.scout_models: dict[int, object] = {}
        self.judge_model = None

    def load_judge(self):
        """Load the judge model from ``judge_path``.

        Returns:
            The loaded model, or ``None`` if the file does not exist.
        """
        self.judge_model = joblib.load(self.judge_path) if os.path.exists(self.judge_path) else None
        return self.judge_model

    def load_all_scouts(self) -> None:
        """Replace ``scout_models`` with every scout pickle found on disk.

        Models in ``model_dir`` are loaded first. Pickles in the relative legacy
        folder ``./models`` override them per part id; a legacy file that fails
        to load is skipped.
        """
        self.scout_models = {}

        if os.path.exists(self.model_dir):
            for file_name in os.listdir(self.model_dir):
                if file_name.startswith("scout_model_") and file_name.endswith(".pkl"):
                    part_id = int(file_name.split("_")[-1].split(".")[0])
                    self.scout_models[part_id] = joblib.load(os.path.join(self.model_dir, file_name))

        # Older runs saved pickles relative to the working directory; keep them usable.
        legacy_dir = "models"
        if os.path.isdir(legacy_dir):
            for file_name in os.listdir(legacy_dir):
                if file_name.startswith("scout_model_") and file_name.endswith(".pkl"):
                    try:
                        part_id = int(file_name.split("_")[-1].split(".")[0])
                        self.scout_models[part_id] = joblib.load(os.path.join(legacy_dir, file_name))
                    except Exception as exc:
                        print(f"Fehler beim Laden von {file_name}: {exc}")
