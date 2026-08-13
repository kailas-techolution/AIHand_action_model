"""Shared fixtures.

Every test redirects the artefact workspace into a tmp_path, so a run never writes into
the developer's real outputs directory.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    from cognitive_action_model.core import settings as settings_module

    monkeypatch.setenv("CAM_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("CAM_LOG_LEVEL", "ERROR")
    settings_module.get_settings.cache_clear()
    yield settings_module.get_settings()
    settings_module.get_settings.cache_clear()


@pytest.fixture
def scene_image() -> Image.Image:
    return Image.new("RGB", (640, 480), (90, 90, 90))


@pytest.fixture
def square_mask() -> np.ndarray:
    """A 200x100 rectangle at (100, 50)."""
    mask = np.zeros((480, 640), dtype=bool)
    mask[50:150, 100:300] = True
    return mask


@pytest.fixture
def make_detection():
    from cognitive_action_model.core.geometry import describe_mask, mask_bbox

    def _make(mask: np.ndarray, label: str = "thing", score: float = 0.9) -> dict:
        bbox = list(mask_bbox(mask))
        detection = {"id": 1, "label": label, "query_phrase": label, "score": score, "bbox": bbox}
        detection.update(describe_mask(bbox, mask))
        detection["mask"] = mask
        return detection

    return _make
