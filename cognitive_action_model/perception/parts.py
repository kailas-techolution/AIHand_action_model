"""Geometric discovery of repeated parts.

Open-vocabulary detection cannot separate four identical box flaps: every phrase
("left box flap", "right box flap", ...) returns the whole box or the same corner. So
parts are found by *shape* instead of by words.

The method that works, and why the obvious version fails:

* Prompt the segmenter on a dense grid of points across the parent object.
* Keep **all three** masks the segmenter proposes per point. Keeping only its most
  confident mask is what failed for months — for a point on a flap, the confident answer
  is the flap merged with the box body; the flap alone is one of the other two proposals.
* Score every candidate by what a flap physically is: a flat, convex, four-cornered facet
  of uniform shading that reaches the object's silhouette and does not cover its centre.
  Shading uniformity is the discriminator — a merged flap+body region spans both lit and
  shadowed cardboard, a single facet does not.
* Select greedily with an overlap cap, then name each part by its compass bearing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

Detection = dict[str, Any]


def partness(
    mask: np.ndarray,
    parent: Detection,
    gray: np.ndarray,
    segmenter_score: float,
) -> tuple[float, dict[str, Any]]:
    """Score how much a mask looks like a flat facet of the parent object.

    Returns ``(-1, {})`` for anything disqualified outright.
    """
    cx, cy = parent["centroid"]
    ix, iy = int(round(cx)), int(round(cy))
    # An appendage never covers the body's own centre; a face region does.
    if 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and mask[iy, ix]:
        return -1.0, {}

    try:
        import cv2

        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return -1.0, {}
        contour = max(contours, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(contour)) or 1.0
        convexity = cv2.contourArea(contour) / hull_area
        corners = len(cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True))
    except Exception:
        convexity, corners = 1.0, 4

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return -1.0, {}
    x0, y0, x1, y1 = parent["bbox"]
    radius = max(x1 - x0, y1 - y0) / 2.0 or 1.0
    reach = float(np.hypot(xs - cx, ys - cy).max()) / radius
    homogeneity = 1.0 / (1.0 + float(gray[mask].std()) / 12.0)
    quadness = 1.0 if 4 <= corners <= 6 else 0.55 if corners <= 8 else 0.25

    quality = (
        0.30 * convexity
        + 0.25 * quadness
        + 0.25 * homogeneity
        + 0.12 * min(reach, 1.2)
        + 0.08 * segmenter_score
    )
    return quality, {
        "convexity": round(convexity, 2),
        "corners": corners,
        "homogeneity": round(homogeneity, 2),
        "reach": round(reach, 2),
    }


#: Below this, a region does not look like a facet of its parent and is not a part.
QUALITY_FLOOR = 0.55


def part_quality(detection: Detection, parent: Detection, gray: np.ndarray) -> tuple[float, dict]:
    """Score an existing detection with the same test the geometric search uses.

    Text grounding and geometric search must be held to one standard. Without this, a
    detector asked for "left box flap" happily returns the whole box body, and because it
    was *labelled* a flap it counted as one - which then suppressed the geometric search
    that would have found the real flaps.
    """
    mask = detection.get("mask")
    if mask is None or not mask.any():
        return -1.0, {}
    return partness(mask, parent, gray, float(detection.get("score") or 0.5))


def looks_like_part(detection: Detection, parent: Detection, gray: np.ndarray) -> bool:
    quality, _ = part_quality(detection, parent, gray)
    return quality >= QUALITY_FLOOR


def grid_points(parent: Detection, grid: int) -> list[list[float]]:
    """Prompt points spread over the parent, kept inside its mask when there is one."""
    mask = parent.get("mask")
    x0, y0, x1, y1 = parent["bbox"]
    points: list[list[float]] = []
    for row in range(grid):
        for col in range(grid):
            px = x0 + (x1 - x0) * (col + 0.5) / grid
            py = y0 + (y1 - y0) * (row + 0.5) / grid
            if mask is not None:
                ix, iy = int(px), int(py)
                if not (0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1]):
                    continue
                if not mask[iy, ix]:
                    continue
            points.append([float(px), float(py)])
    return points


def name_by_position(parts: list[Detection], parent: Detection) -> list[Detection]:
    """Name parts by compass bearing from the parent's centre.

    Each part claims the nearest free sector, so four flaps come out as four different
    names instead of "front" twice.
    """
    cx, cy = parent["centroid"]
    sectors = {"right": 0.0, "front": 90.0, "left": 180.0, "back": 270.0}

    bearings = []
    for part in parts:
        dx = part["centroid"][0] - cx
        dy = part["centroid"][1] - cy
        bearings.append((part, math.degrees(math.atan2(dy, dx)) % 360))

    def separation(a: float, b: float) -> float:
        return min(abs(a - b), 360 - abs(a - b))

    pairs = sorted(
        (
            (separation(angle, target), id(part), part, name)
            for part, angle in bearings
            for name, target in sectors.items()
        ),
        key=lambda item: (item[0], item[1]),
    )
    assigned: dict[int, str] = {}
    used: set[str] = set()
    for _, key, _part, name in pairs:
        if key in assigned or name in used:
            continue
        assigned[key] = name
        used.add(name)

    overflow = 1
    for part, _ in bearings:
        name = assigned.get(id(part))
        if name is None:
            name = f"extra {overflow}"
            overflow += 1
        part["instance"] = name
        part["base_label"] = part["label"]
        part["label"] = f"{part['label']} ({name})"
    return parts
