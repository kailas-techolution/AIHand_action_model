"""Perception: open-vocabulary grounding, promptable segmentation and part discovery."""

from .filters import SIDE_WORDS, deduplicate, disambiguate, drop_specks, shares_side, side_conflict
from .service import PerceptionService, public_detection, select_device

__all__ = [
    "PerceptionService", "SIDE_WORDS", "deduplicate", "disambiguate", "drop_specks",
    "public_detection", "select_device", "shares_side", "side_conflict",
]
