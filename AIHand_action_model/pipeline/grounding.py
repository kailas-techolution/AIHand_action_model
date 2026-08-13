"""Tying the plan to what perception actually saw.

The model names targets in its own words; perception names them in the detector's words.
This module reconciles the two, and refuses to reconcile them when the evidence is bad.
That refusal matters more than the matching: a plan that confidently points at the wrong
mask is worse than one that admits a step is not localised.

Rules that took real debugging to get right:

* A left part never matches a right one, even when both share the noun. Instance labels
  carry the qualifier, so side agreement is judged on the full label, not the base phrase.
* A step that already matched a specific part instance is never re-matched by part word -
  doing so collapsed four flaps onto whichever flap was smallest.
* A part detected far from the object it belongs to (a "bottle cap" across the room) is
  rejected, and its step becomes ungrounded rather than silently mis-grounded.
"""

from __future__ import annotations

import difflib
from typing import Any

import numpy as np

from ..core.geometry import largest_component
from ..embodiment.profile import EmbodimentProfile
from ..perception.filters import shares_side, side_conflict

Detection = dict[str, Any]


def normalise(text: str | None) -> str:
    return (text or "").lower().replace("_", " ").replace("-", " ").strip()


# ------------------------------------------------------------------- matching


def fuzzy_match(
    target: str | None, detections: list[Detection], cutoff: float = 0.55
) -> Detection | None:
    """Best detection for a target name, or None when nothing is close enough."""
    if not target or not detections:
        return None
    wanted = normalise(target)
    best: Detection | None = None
    best_score = 0.0

    for detection in detections:
        label = normalise(detection.get("label"))
        # Judge side agreement on the instance label. Doing it on the bare query phrase
        # lets "flap (right)" match "left box flap", since both contain "flap".
        if side_conflict(wanted, label):
            continue

        score = 0.0
        for candidate in (detection.get("label"), detection.get("query_phrase")):
            if not candidate:
                continue
            normalised = normalise(candidate)
            if wanted in normalised or normalised in wanted:
                candidate_score = 0.9
            else:
                candidate_score = difflib.SequenceMatcher(None, wanted, normalised).ratio()
                shared = set(wanted.split()) & set(normalised.split())
                if shared:
                    candidate_score = max(candidate_score, 0.6 + 0.1 * len(shared))
            score = max(score, candidate_score)

        if shares_side(wanted, label):
            score += 0.2
        if detection.get("instance") and not shares_side(wanted, wanted):
            score -= 0.05  # target names no instance; do not lock onto an arbitrary one

        if score > best_score:
            best, best_score = detection, score
    return best if best_score >= cutoff else None


def near_detection(detection: Detection, parent: Detection | None, margin: float = 0.4) -> bool:
    """Is a part on or around the object it claims to belong to?"""
    if detection is None or parent is None:
        return True
    px0, py0, px1, py1 = parent["bbox"]
    pad_x, pad_y = margin * abs(px1 - px0), margin * abs(py1 - py0)
    cx, cy = detection["centroid"]
    return (px0 - pad_x) <= cx <= (px1 + pad_x) and (py0 - pad_y) <= cy <= (py1 + pad_y)


def part_match(
    contact_region: str | None,
    detections: list[Detection],
    profile: EmbodimentProfile,
    parent: Detection | None = None,
) -> Detection | None:
    """The detection naming the specific part a step touches, if there is one."""
    if not isinstance(contact_region, str) or not detections:
        return None
    region = normalise(contact_region)
    for word in profile.part_words:
        if word not in region:
            continue
        candidates = [
            d
            for d in detections
            if word in normalise(d.get("label")) and not side_conflict(region, normalise(d.get("label")))
        ]
        aligned = [d for d in candidates if shares_side(region, normalise(d.get("label")))]
        candidates = aligned or candidates
        if parent is not None:
            plausible = [d for d in candidates if near_detection(d, parent)]
            if not plausible:
                return None  # the only match is nowhere near its parent
            candidates = plausible
        if candidates:
            return min(candidates, key=lambda d: d.get("area_px") or float("inf"))
    return None


def object_lookup(
    understanding: dict[str, Any], detections: list[Detection]
) -> dict[str, Detection]:
    """Map both scene object names and detector labels onto detections."""
    lookup: dict[str, Detection] = {}
    for detection in detections:
        for key in (detection.get("label"), detection.get("query_phrase")):
            if key:
                lookup.setdefault(normalise(key), detection)
    for obj in ((understanding.get("scene") or {}).get("objects") or []):
        name = obj.get("name") or ""
        phrase = obj.get("grounding_phrase") or ""
        detection = lookup.get(normalise(phrase)) or fuzzy_match(phrase, detections)
        if detection is not None and name:
            lookup.setdefault(normalise(name), detection)
    return lookup


def role_targets(
    understanding: dict[str, Any],
    detections: list[Detection],
    profile: EmbodimentProfile,
) -> tuple[dict[str, Detection], dict[str, tuple[str, Detection]]]:
    """Which detection each involved actor is meant to touch.

    Holders resolve first, because the object a holder grips is the spatial reference for
    the parts the manipulators work on.
    """
    assignments = ((understanding or {}).get("coordination") or {}).get("assignments") or {}
    objects = {
        normalise(o.get("name")): o.get("grounding_phrase") or o.get("name")
        for o in ((understanding.get("scene") or {}).get("objects") or [])
    }
    ordered = [a.id for a in profile.holders()] + [a.id for a in profile.manipulators()]

    resolved: dict[str, Detection] = {}
    rejected: dict[str, tuple[str, Detection]] = {}
    anchor_id = next((a.id for a in profile.holders()), None)

    for actor_id in ordered:
        block = assignments.get(actor_id) or {}
        if not block.get("involved"):
            continue
        target = block.get("target")
        if not isinstance(target, str):
            continue
        detection = fuzzy_match(target, detections) or fuzzy_match(
            objects.get(normalise(target), ""), detections
        )
        if detection is None:
            continue
        parent = resolved.get(anchor_id) if anchor_id else None
        is_part = any(word in normalise(target) for word in profile.part_words)
        if is_part and parent is not None and not near_detection(detection, parent):
            rejected[actor_id] = (target, detection)
            continue
        resolved[actor_id] = detection
    return resolved, rejected


# ------------------------------------------------------------- part instances


def expected_part_counts(
    understanding: dict[str, Any], profile: EmbodimentProfile
) -> dict[str, int]:
    """How many instances of each part word the scene analysis expects."""
    wanted: dict[str, set[str]] = {}
    for obj in ((understanding.get("scene") or {}).get("objects") or []):
        phrase = normalise(obj.get("grounding_phrase") or obj.get("name"))
        for word in profile.part_words:
            if word in phrase:
                wanted.setdefault(word, set()).add(phrase)
                break
    return {word: len(phrases) for word, phrases in wanted.items()}


def covers_parent(detection: Detection, detections: list[Detection], threshold: float = 0.45) -> bool:
    """A 'flap' spanning most of the biggest object is really that object."""
    largest = max((d.get("area_px") or 0) for d in detections)
    return bool(largest and (detection.get("area_px") or 0) > threshold * largest)


def body_mask_of(parent: Detection, parts: list[Detection]) -> np.ndarray | None:
    """The parent minus its parts, so a hold grips the body rather than a flap tip."""
    if parent.get("mask") is None:
        return None
    body = parent["mask"].copy()
    for part in parts:
        if part.get("mask") is not None:
            body &= ~part["mask"]
    body = largest_component(body)
    if body.sum() > 0.15 * (parent.get("area_px") or 1):
        return body
    return None


def anchor_centroid(detections: list[Detection]) -> np.ndarray | None:
    """Centre of the largest detection - stands in for the body of the scene."""
    if not detections:
        return None
    largest = max(detections, key=lambda d: d.get("area_px") or 0)
    return np.array([float(largest["centroid"][0]), float(largest["centroid"][1])])
