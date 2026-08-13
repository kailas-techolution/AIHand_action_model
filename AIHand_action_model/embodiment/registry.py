"""Profile discovery and caching.

Profiles are YAML files in ``settings.profiles_dir``. The registry finds them, validates
them once and caches the result, so switching robots is a configuration change
(``AIHAND_EMBODIMENT=<name>``) rather than a code change.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core.errors import ProfileNotFoundError
from ..core.settings import Settings, get_settings
from .profile import EmbodimentProfile, load_profile_file


def profile_paths(settings: Settings | None = None) -> dict[str, Path]:
    """Every profile the service can see, by name."""
    settings = settings or get_settings()
    directory = settings.profiles_dir
    if not directory.exists():
        return {}
    return {path.stem: path for path in sorted(directory.glob("*.yaml"))}


@lru_cache(maxsize=8)
def _load_cached(path_str: str, mtime: float) -> EmbodimentProfile:
    """Cache keyed by path *and* mtime, so editing a profile picks it up on reload."""
    return load_profile_file(Path(path_str))


def get_profile(name: str | None = None, settings: Settings | None = None) -> EmbodimentProfile:
    """Load a profile by name, defaulting to the configured embodiment."""
    settings = settings or get_settings()
    name = name or settings.embodiment
    available = profile_paths(settings)
    path = available.get(name)
    if path is None:
        raise ProfileNotFoundError(
            f"embodiment profile {name!r} not found in {settings.profiles_dir}",
            details={"available": sorted(available)},
        )
    return _load_cached(str(path), path.stat().st_mtime)


def list_profiles(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Short descriptions of every available profile, for the API and the UI."""
    settings = settings or get_settings()
    listed: list[dict[str, Any]] = []
    for name, path in profile_paths(settings).items():
        try:
            profile = _load_cached(str(path), path.stat().st_mtime)
        except Exception as exc:  # a broken profile must not hide the healthy ones
            listed.append({"name": name, "valid": False, "error": str(exc)})
            continue
        listed.append(
            {
                "name": profile.name,
                "display_name": profile.display_name,
                "description": profile.description,
                "version": profile.version,
                "actors": profile.actor_ids,
                "tools": sorted(profile.tools),
                "output_adapter": profile.output_adapter,
                "valid": True,
                "is_default": profile.name == settings.embodiment,
            }
        )
    return listed


def clear_cache() -> None:
    _load_cached.cache_clear()
