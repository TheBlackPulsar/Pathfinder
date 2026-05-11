"""Filesystem roots for models, settings YAML, and supply_chain_data.csv."""

from __future__ import annotations

from pathlib import Path


def core_app_directory() -> Path:
    return Path(__file__).resolve().parent.parent


def backend_root() -> Path:
    return core_app_directory().parent.parent


def supply_chain_paths() -> dict[str, str]:
    core = core_app_directory()
    root = backend_root()
    model_dir = root / "models"
    return {
        "base_path": str(root),
        "model_dir": str(model_dir),
        "judge_path": str(model_dir / "judge_model.pkl"),
        "settings_path": str(core / "settings.yaml"),
        "settings_default_path": str(core / "settings_default.yaml"),
        "data_path": str(root / "supply_chain_data.csv"),
    }
