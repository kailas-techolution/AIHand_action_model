"""The federation seam: robots are described by data, not code."""

from .profile import Actor, EmbodimentProfile, Tool, load_profile_file
from .registry import clear_cache, get_profile, list_profiles

__all__ = [
    "Actor", "EmbodimentProfile", "Tool", "clear_cache", "get_profile",
    "list_profiles", "load_profile_file",
]
