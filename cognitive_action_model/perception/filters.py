"""Detection filters.

Three filters run in a fixed order after grounding, each for a different reason. They
are deliberately separate — merging them reintroduces bugs that took real effort to find.

1. :func:`deduplicate` — cross-label and geometric. An open-vocabulary detector happily
   returns the *whole box* for the phrase "box flap"; whichever member of an overlapping
   group scored highest wins, regardless of what it was called.
2. :func:`drop_specks` — intra-label and relative. Asking for "box flap" also matches the
   little printed icons on the cardboard. Judged against the largest hit for the *same
   phrase*, so a genuinely small object still survives when it is the only match.
3. :func:`disambiguate` — names repeated instances ("box flap (left)") so a plan can
   address them individually.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..core.geometry import region_iou

Detection = dict[str, Any]
Reporter = Callable[[str], None]

#: Spatial qualifiers. These exact words must agree with the compass names used by part
#: discovery and with the side-conflict logic in grounding, or matching silently breaks.
SIDE_WORDS: tuple[tuple[str, str], ...] = (
    ("left", "right"),
    ("front", "back"),
    ("top", "bottom"),
    ("upper", "lower"),
)


def drop_slivers(boxes: np.ndarray, keep: Any, min_side: float = 12.0) -> list[int]:
    """Discard degenerate boxes before they ever reach the segmenter."""
    good = [
        index
        for index in keep
        if (boxes[index][2] - boxes[index][0]) >= min_side
        and (boxes[index][3] - boxes[index][1]) >= min_side
    ]
    return good or list(keep[:1])


def deduplicate(
    detections: list[Detection], report: Reporter, iou_threshold: float = 0.85
) -> list[Detection]:
    """Keep the best-scoring detection of each overlapping group, ignoring labels."""
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda d: -d["score"]):
        duplicate = next((k for k in kept if region_iou(detection, k) > iou_threshold), None)
        if duplicate is None:
            kept.append(detection)
            continue
        report(
            f"dropped '{detection['label']}' ({detection['score']}) - "
            f"{region_iou(detection, duplicate):.2f} IoU with '{duplicate['label']}' "
            f"({duplicate['score']})"
        )
    return kept


def drop_specks(
    detections: list[Detection], report: Reporter, ratio: float = 0.2
) -> list[Detection]:
    """Within one phrase, drop instances far smaller than that phrase's largest hit."""
    largest: dict[str, float] = {}
    for detection in detections:
        key = detection["label"].lower()
        largest[key] = max(largest.get(key, 0.0), float(detection.get("area_px") or 0))

    kept: list[Detection] = []
    for detection in detections:
        key = detection["label"].lower()
        area = float(detection.get("area_px") or 0)
        if largest[key] and area < ratio * largest[key]:
            report(
                f"dropped '{detection['label']}' at {detection['centroid']} - {int(area)}px is "
                f"{area / largest[key]:.0%} of the largest '{detection['label']}', likely surface detail"
            )
            continue
        kept.append(detection)
    return kept


def disambiguate(detections: list[Detection]) -> list[Detection]:
    """Give repeated parts distinguishable names: 'box flap (left)', '(top)' ...

    Without this, four flaps are four objects all called "box flap" and no plan can
    address them individually.
    """
    groups: dict[str, list[Detection]] = {}
    for detection in detections:
        groups.setdefault(detection["label"].lower().strip(), []).append(detection)

    for label, group in groups.items():
        if len(group) < 2:
            continue
        xs = [d["centroid"][0] for d in group]
        ys = [d["centroid"][1] for d in group]
        # midpoint of the extremes, not the mean: robust when instances cluster
        mid_x, mid_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        spread_x, spread_y = max(xs) - min(xs), max(ys) - min(ys)

        for detection in sorted(group, key=lambda d: -d["score"]):
            cx, cy = detection["centroid"]
            if spread_x >= spread_y:
                primary = "left" if cx < mid_x else "right"
                secondary = "top" if cy < mid_y else "bottom"
            else:
                primary = "top" if cy < mid_y else "bottom"
                secondary = "left" if cx < mid_x else "right"
            qualifier = primary
            same_side = sum(1 for d in group if (d["centroid"][0] < mid_x) == (cx < mid_x))
            if same_side > 2:
                qualifier = f"{primary} {secondary}"
            detection["instance"] = qualifier
            detection["base_label"] = label
            detection["label"] = f"{label} ({qualifier})"
    return detections


def side_conflict(first: str, second: str) -> bool:
    """True when two names denote opposite sides - a left part never matches a right one."""
    for low, high in SIDE_WORDS:
        if (low in first and high in second) or (high in first and low in second):
            return True
    return False


def shares_side(first: str, second: str) -> bool:
    """True when both names carry the same spatial qualifier."""
    return any(word in first and word in second for pair in SIDE_WORDS for word in pair)
