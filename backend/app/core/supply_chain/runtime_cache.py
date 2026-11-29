"""In-memory caches for work that is identical while data, settings and models stay put.

Keys use the dataset mtime, the settings mtime and a generation counter.
The counter moves in ``train`` because a replaced model can reuse a previous
object id. Entries are cleared when the dataset, settings or models change.
"""

from __future__ import annotations

import copy
import os
import threading
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from app.core.supply_chain.paths import supply_chain_paths


_LOCK = threading.Lock()
_MISSING = object()
_generation = 0


class _Flight:
    """One in-progress computation shared by every caller of the same key."""

    def __init__(self):
        self.event: threading.Event = threading.Event()
        self.value: Any = _MISSING
        self.error: BaseException | None = None


_values: dict[tuple, object] = {}
_inflight: dict[tuple, _Flight] = {}
_anchor_fits: dict[tuple, object] = {}
_anchor_locks: dict[tuple, threading.Lock] = {}


def file_mtime(path: str) -> float:
    """Return the modification time of ``path``, or 0 when the file is missing."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def settings_mtime() -> float:
    """Return the modification time of the active settings file."""
    return file_mtime(supply_chain_paths()["settings_path"])


def model_generation() -> int:
    """Return the training generation. It increases after each successful train."""
    return _generation


def bump_model_generation() -> int:
    """Invalidate model-keyed caches after the live models are replaced."""
    global _generation
    with _LOCK:
        _generation += 1
        return _generation


def clear_runtime_caches() -> None:
    """Drop every memoized frame, ranking and explanation derived from the current files."""
    with _LOCK:
        _values.clear()
        _anchor_fits.clear()
        _anchor_locks.clear()
    # guide_format imports this module, so its cache is cleared through a local import.
    from app.core.supply_chain.guide_format import clear_guide_caches

    clear_guide_caches()


def load_yaml_mapping(path: str) -> dict:
    """Return the parsed YAML mapping at ``path``, reusing it until the file changes.

    Returns:
        The parsed mapping, or an empty dict when the file is missing, empty,
        or not a mapping. Callers must not mutate the returned dict.
    """
    if not os.path.exists(path):
        return {}

    def read() -> dict:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except OSError as exc:
            print(f"Fehler beim Laden von {path}: {exc}")
            return {}
        return data if isinstance(data, dict) else {}

    loaded = remember(("yaml", path, file_mtime(path)), read)
    return loaded if isinstance(loaded, dict) else {}


def load_csv_frame(path: str) -> pd.DataFrame:
    """Return the CSV at ``path``, read once per modification time.

    The returned frame is shared. Callers that write to it must copy first.
    """
    return remember(("csv", path, file_mtime(path)), lambda: pd.read_csv(path))


def load_prepared_frame(
    data_path: str,
    prepare_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame | None:
    """Return the scout-prepared dataset, or ``None`` when the file is missing.

    Args:
        data_path: Supplier CSV.
        prepare_fn: Adds derived scout columns, including compliance.

    Returns:
        The prepared frame shared by later callers, or ``None`` when the file
        is missing. Callers that write to the frame must copy it first.
        Compliance columns follow the settings file, so the key includes its mtime.
    """
    if not os.path.exists(data_path):
        return None
    token = ("prepared", data_path, file_mtime(data_path), settings_mtime())
    return remember(token, lambda: prepare_fn(load_csv_frame(data_path)))


def remember(key: tuple, build: Callable[[], Any]) -> Any:
    """Return the stored value for ``key``, computing it once when callers overlap.

    Args:
        key: Identity of the result. It must include every input that would change it.
        build: Zero-argument factory. Only one of the overlapping callers runs it.

    Returns:
        The stored object. Callers share it and must not mutate it.

    Raises:
        Exception: Whatever ``build`` raised. Every overlapping caller sees that exception.
    """
    with _LOCK:
        cached = _values.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        flight = _inflight.get(key)
        owner = flight is None
        if owner:
            flight = _Flight()
            _inflight[key] = flight
    if not owner:
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        return flight.value

    try:
        value = build()
    except BaseException as exc:
        flight.error = exc
        with _LOCK:
            _inflight.pop(key, None)
        flight.event.set()
        raise
    flight.value = value
    with _LOCK:
        _values[key] = value
        _inflight.pop(key, None)
    flight.event.set()
    return value


def remember_copy(key: tuple, build: Callable[[], Any]) -> Any:
    """Like ``remember``, but each caller receives its own deep copy.

    Args:
        key: Identity of the result, as for ``remember``.
        build: Zero-argument factory for the value stored in the cache.

    Returns:
        A deep copy, so a caller can change its result without changing the cache.
    """
    stored = remember(key, build)
    return copy.deepcopy(stored)


def anchor_fit(key: tuple, build: Callable[[], Any]) -> Any:
    """Return the fitted Anchors explainer for ``key``, building it once.

    ``explain`` stays outside this cache: each call draws its own unseeded rule.
    The lock is the same one ``anchor_explain`` uses, so one explainer is never
    entered from two threads.

    Args:
        key: Dataset, settings and model generation that the fit depends on.
        build: Factory that fits one explainer. Only the first caller for ``key`` runs it.

    Returns:
        The shared fitted explainer. Call ``anchor_explain`` to use it.
    """
    lock = _lock_for_anchor(key)
    with lock:
        fit = _anchor_fits.get(key)
        if fit is None:
            fit = build()
            _anchor_fits[key] = fit
        return fit


def anchor_explain(key: tuple, explainer: Any, row: np.ndarray, threshold: float) -> Any:
    """Run one Anchors explanation without sharing the explainer across threads.

    Args:
        key: Same key that ``anchor_fit`` used for this explainer.
        explainer: Fitted Anchors explainer.
        row: One float32 feature row.
        threshold: Precision the rule must keep. The live call uses 0.70.

    Returns:
        The Alibi explanation. It is not cached: each call draws its own rule.
    """
    lock = _lock_for_anchor(key)
    with lock:
        return explainer.explain(row, threshold=threshold)


def _lock_for_anchor(key: tuple) -> threading.Lock:
    with _LOCK:
        lock = _anchor_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _anchor_locks[key] = lock
        return lock
