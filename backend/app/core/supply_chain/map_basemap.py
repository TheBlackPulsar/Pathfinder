"""CARTO basemap address for the route map.

The committed settings file keeps ``map.carto_api_key`` empty. A real value
typed there wins. An empty field or a placeholder falls back to the gitignored
``settings.local.yaml``, so a development key is never committed.
"""

from __future__ import annotations

from app.core.supply_chain.runtime_cache import load_yaml_mapping

_LIGHT_TILE_URL = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
_PLACEHOLDERS = {"", "your_carto_api_key", "your_key", "changeme"}


def _configured_key(settings_path: str) -> str | None:
    data = load_yaml_mapping(settings_path)
    raw = (data.get("map") or {}).get("carto_api_key")
    if raw is None:
        return None
    text = str(raw).strip()
    if text.lower() in _PLACEHOLDERS:
        return None
    return text


def resolve_carto_api_key(settings_path: str, local_path: str) -> str:
    """Return the CARTO key to request map tiles with.

    Args:
        settings_path: The editable settings file. A non-placeholder key here wins.
        local_path: Gitignored development file used when the settings field is
            empty or still a placeholder.

    Returns:
        The key, or an empty string when neither file has one.
    """
    configured = _configured_key(settings_path)
    if configured:
        return configured
    return _configured_key(local_path) or ""


def basemap_tile_url(settings_path: str, local_path: str) -> str:
    """Return the light CARTO tile URL, with ``key`` only when one is configured.

    Args:
        settings_path: The editable settings file.
        local_path: Gitignored development file.

    Returns:
        The ``light_all`` tile template. Without a key the URL is unchanged.
    """
    key = resolve_carto_api_key(settings_path, local_path)
    if not key:
        return _LIGHT_TILE_URL
    return f"{_LIGHT_TILE_URL}?key={key}"
