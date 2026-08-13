"""Shared 2D geometry.

Perception, motion synthesis and rendering all need the same primitives - mask
statistics, overlap, snapping, extremal points. They live here once so the three
subsystems cannot drift apart.

Coordinates are image pixels throughout: origin top-left, x right, y down.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

Point = tuple[float, float]
BBox = tuple[float, float, float, float]


# --------------------------------------------------------------------- vectors


def as_vector(point: Sequence[float]) -> np.ndarray:
    return np.array([float(point[0]), float(point[1])], dtype=float)


def as_points(raw: Iterable[Sequence[float]] | None) -> list[np.ndarray]:
    """Parse a loosely-typed list of [x, y] pairs, skipping anything malformed."""
    points: list[np.ndarray] = []
    for item in raw or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            points.append(as_vector(item))
        except (TypeError, ValueError):
            continue
    return points


def unit(vector: np.ndarray, fallback: Point = (0.0, -1.0)) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else np.array(fallback, dtype=float)


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def clamp_point(point: Sequence[float], size: tuple[int, int]) -> Point:
    width, height = size
    return (
        float(np.clip(float(point[0]), 0, width - 1)),
        float(np.clip(float(point[1]), 0, height - 1)),
    )


def round_points(points: Iterable[Sequence[float]], size: tuple[int, int], nd: int = 1) -> list[list[float]]:
    """Clamp into the image and round - the canonical form for emitted trajectories."""
    return [[round(x, nd), round(y, nd)] for x, y in (clamp_point(p, size) for p in points)]


def path_length(points: Sequence[Sequence[float]]) -> float:
    return sum(distance(a, b) for a, b in zip(points, points[1:]))


def path_span(points: Sequence[Sequence[float]]) -> float:
    """Largest separation between any two points - how far the motion actually goes."""
    if len(points) < 2:
        return 0.0
    array = np.array([[float(p[0]), float(p[1])] for p in points])
    diffs = array[:, None, :] - array[None, :, :]
    return float(np.sqrt((diffs ** 2).sum(-1)).max())


# ----------------------------------------------------------------------- masks


def mask_bbox(mask: np.ndarray) -> BBox:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = ix * iy
    union = abs((ax1 - ax0) * (ay1 - ay0)) + abs((bx1 - bx0) * (by1 - by0)) - intersection
    return float(intersection / union) if union > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def region_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Overlap of two detections, by mask when both have one, else by box."""
    mask_a, mask_b = a.get("mask"), b.get("mask")
    if mask_a is not None and mask_b is not None:
        return mask_iou(mask_a, mask_b)
    return bbox_iou(a["bbox"], b["bbox"])


def polygon_of(mask: np.ndarray, max_points: int = 40) -> list[list[int]]:
    """Simplified outer contour - for drawing and for compact JSON."""
    try:
        import cv2

        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return []
        contour = max(contours, key=cv2.contourArea)
        epsilon = 0.004 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(approx) > max_points:
            approx = approx[:: int(np.ceil(len(approx) / max_points))]
        return [[int(x), int(y)] for x, y in approx]
    except Exception:
        return []


def largest_component(mask: np.ndarray, kernel: int = 7) -> np.ndarray:
    """Biggest connected blob, dropping slivers left behind when parts are subtracted."""
    try:
        import cv2

        block = np.ones((kernel, kernel), np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), block, iterations=1)
        count, labels = cv2.connectedComponents(eroded)
        if count <= 1:
            return mask
        sizes = [(labels == index).sum() for index in range(1, count)]
        keep = labels == (int(np.argmax(sizes)) + 1)
        grown = cv2.dilate(keep.astype(np.uint8), block, iterations=1).astype(bool)
        return np.logical_and(grown, mask)
    except Exception:
        return mask


def describe_mask(bbox: Sequence[float], mask: np.ndarray | None) -> dict[str, Any]:
    """Centroid, area, edge anchors and contour for a detected region.

    Falls back to box statistics when segmentation is unavailable, so downstream
    code never has to branch on whether a mask exists.
    """
    x0, y0, x1, y1 = (float(v) for v in bbox)
    described: dict[str, Any] = {
        "centroid": [round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)],
        "area_px": round(abs((x1 - x0) * (y1 - y0)), 1),
        "has_mask": False,
        "polygon": [],
        "anchors": {},
    }
    if mask is None or not mask.any():
        return described

    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    top, bottom, left, right = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    described.update(
        {
            "centroid": [round(cx, 1), round(cy, 1)],
            "area_px": int(mask.sum()),
            "has_mask": True,
            "mask_bbox": [left, top, right, bottom],
            "anchors": {
                "center": [round(cx, 1), round(cy, 1)],
                "top_edge": [round(float(xs[ys == top].mean()), 1), top],
                "bottom_edge": [round(float(xs[ys == bottom].mean()), 1), bottom],
                "left_edge": [left, round(float(ys[xs == left].mean()), 1)],
                "right_edge": [right, round(float(ys[xs == right].mean()), 1)],
            },
            "polygon": polygon_of(mask),
        }
    )
    return described


# ------------------------------------------------------------------- contacts


def contains_point(region: dict[str, Any], point: Sequence[float]) -> bool:
    mask = region.get("mask")
    if mask is None:
        x0, y0, x1, y1 = region["bbox"]
        return x0 <= point[0] <= x1 and y0 <= point[1] <= y1
    x, y = int(round(float(point[0]))), int(round(float(point[1])))
    height, width = mask.shape
    return bool(0 <= x < width and 0 <= y < height and mask[y, x])


def snap_to_region(region: dict[str, Any], point: Sequence[float]) -> Point:
    """Nearest point actually on the region - contacts must touch the object."""
    mask = region.get("mask")
    if mask is None or not mask.any():
        x0, y0, x1, y1 = region["bbox"]
        return (float(np.clip(point[0], x0, x1)), float(np.clip(point[1], y0, y1)))
    ys, xs = np.nonzero(mask)
    index = int(np.argmin((xs - float(point[0])) ** 2 + (ys - float(point[1])) ** 2))
    return (float(xs[index]), float(ys[index]))


def extreme_point(region: dict[str, Any], reference: Sequence[float], farthest: bool = True) -> np.ndarray | None:
    """The region's point farthest from / nearest to a reference.

    For a flap this is the free outer edge (farthest from the body) and the crease
    it folds about (nearest to it).
    """
    if region is None or reference is None:
        return None
    candidates = as_points(region.get("polygon"))
    if not candidates:
        centroid = region.get("centroid")
        return as_vector(centroid) if centroid else None
    origin = as_vector(reference)
    distances = [float(np.linalg.norm(p - origin)) for p in candidates]
    return candidates[int(np.argmax(distances) if farthest else np.argmin(distances))]


def near_region(point: Sequence[float], region: dict[str, Any] | None, margin: float = 0.2) -> bool:
    """Is the point on or just around the region's box?"""
    if region is None:
        return True
    x0, y0, x1, y1 = region["bbox"]
    pad_x, pad_y = margin * abs(x1 - x0), margin * abs(y1 - y0)
    return (x0 - pad_x) <= point[0] <= (x1 + pad_x) and (y0 - pad_y) <= point[1] <= (y1 + pad_y)


def bezier(start: np.ndarray, control: np.ndarray, end: np.ndarray, count: int) -> list[np.ndarray]:
    """Quadratic Bezier sampled at `count` points, endpoints included."""
    return [
        (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end
        for t in np.linspace(0.0, 1.0, count)
    ]
