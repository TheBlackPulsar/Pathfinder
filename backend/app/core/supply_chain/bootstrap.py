from __future__ import annotations

import os
import shutil

import pandas as pd

from app.core.supply_chain.data_generation import run_data_generation
from app.core.supply_chain.paths import supply_chain_paths
from app.core.supply_chain import training as training_mod


def _ensure_settings(paths: dict[str, str]) -> None:
    if os.path.isfile(paths["settings_path"]):
        return
    if not os.path.isfile(paths["settings_default_path"]):
        raise FileNotFoundError(f"Default-Settings fehlen: {paths['settings_default_path']}")
    shutil.copy2(paths["settings_default_path"], paths["settings_path"])
    print(f"settings.yaml aus Default erzeugt: {paths['settings_path']}")


def _ensure_dataset(paths: dict[str, str]) -> None:
    if os.path.isfile(paths["data_path"]):
        return
    print("Kein supply_chain_data.csv — starte Datengenerierung (dauert beim Erststart)...")
    run_data_generation()
    print("Datensatz erzeugt.")


def _expected_part_ids(data_path: str) -> list[int]:
    df = pd.read_csv(data_path, usecols=["part_id"])
    part_ids = sorted(int(p) for p in df["part_id"].unique())
    return part_ids or list(range(1, 6))


def _models_ready(paths: dict[str, str]) -> bool:
    model_dir = paths["model_dir"]
    if not os.path.isfile(paths["judge_path"]):
        return False
    if not os.path.isfile(os.path.join(model_dir, "metrics.pkl")):
        return False
    for part_id in _expected_part_ids(paths["data_path"]):
        scout_path = os.path.join(model_dir, f"scout_model_{part_id}.pkl")
        if not os.path.isfile(scout_path):
            return False
    return True


def _ensure_models(paths: dict[str, str]) -> None:
    if _models_ready(paths):
        return
    print("Keine vollständigen Modelle — starte Training (Erststart kann dauern)...")
    scout_models: dict[int, object] = {}
    msg, _, _ = training_mod.train_models(
        paths["data_path"],
        paths["model_dir"],
        paths["judge_path"],
        paths["settings_path"],
        scout_models,
    )
    print(msg)


def ensure_runtime_artifacts() -> dict[str, str]:
    """Create the settings file, dataset and models if any of them are missing.

    Runs at import time of the API so a fresh checkout starts without manual
    steps. Generating data and training models can take several minutes on the
    first start.

    Returns:
        The supply chain paths from ``supply_chain_paths``.

    Raises:
        FileNotFoundError: If neither ``settings.yaml`` nor the default settings
            file exists.
    """
    paths = supply_chain_paths()
    os.makedirs(paths["model_dir"], exist_ok=True)
    _ensure_settings(paths)
    _ensure_dataset(paths)
    _ensure_models(paths)
    return paths
