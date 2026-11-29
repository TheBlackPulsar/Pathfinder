from __future__ import annotations

from pathlib import Path


def core_app_directory() -> Path:
    """Return the ``backend/app/core`` directory that holds the settings files."""
    return Path(__file__).resolve().parent.parent


def backend_root() -> Path:
    """Return the ``backend`` directory that holds the dataset and model folder."""
    return core_app_directory().parent.parent


def supply_chain_paths() -> dict[str, str]:
    """Return absolute paths to every runtime file, independent of the working directory.

    Returns:
        A dict with ``base_path``, ``model_dir``, ``judge_path``,
        ``settings_path``, ``settings_default_path``, ``settings_local_path``
        and ``data_path``. The files themselves may not exist yet. The local
        settings file is gitignored and holds a machine-specific map key.
    """
    core = core_app_directory()
    root = backend_root()
    model_dir = root / "models"
    return {
        "base_path": str(root),
        "model_dir": str(model_dir),
        "judge_path": str(model_dir / "judge_model.pkl"),
        "settings_path": str(core / "settings.yaml"),
        "settings_default_path": str(core / "settings_default.yaml"),
        "settings_local_path": str(core / "settings.local.yaml"),
        "data_path": str(root / "supply_chain_data.csv"),
    }
