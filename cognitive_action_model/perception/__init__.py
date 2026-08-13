"""Perception: open-vocabulary grounding, promptable segmentation and part discovery."""

from .filters import SIDE_WORDS, deduplicate, disambiguate, drop_specks, shares_side, side_conflict
from .parts import QUALITY_FLOOR, looks_like_part, part_quality
from .service import PerceptionService, public_detection, select_device

__all__ = [
    "PerceptionService", "QUALITY_FLOOR", "SIDE_WORDS", "deduplicate", "disambiguate",
    "drop_specks", "looks_like_part", "part_quality",
    "public_detection", "select_device", "shares_side", "side_conflict",
]
