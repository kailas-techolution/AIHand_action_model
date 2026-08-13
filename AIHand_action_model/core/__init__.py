"""Cross-cutting foundations: settings, logging, errors, geometry, artefacts, progress."""

from .errors import CamError
from .logging import Category, configure_logging, get_logger
from .progress import ProgressReporter
from .settings import Settings, get_settings
from .workspace import RunWorkspace

__all__ = [
    "CamError",
    "Category",
    "ProgressReporter",
    "RunWorkspace",
    "Settings",
    "configure_logging",
    "get_logger",
    "get_settings",
]
