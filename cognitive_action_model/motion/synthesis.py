"""Geometric motion synthesis.

The reasoning model decides *what* the motion is. This module decides *where it goes*,
from the segmentation masks. That split exists because a 4B vision-language model names
the right action but writes badly scaled coordinate sequences - five-pixel paths on a
thousand-pixel box.

Each step yields three things:

* a **primitive** - the parameterised motion (arc about a hinge, linear translation,
  press, bilateral grip). This is the authoritative geometry. Lula's ``TaskSpacePathSpec``
  takes ``add_linear_path`` / ``add_three_point_arc``, cuRobo's ``plan_grasp`` takes a
  pose plus an approach offset, and Lula's RmpFlow follows target poses. None of them
  want a resampled polyline, and flattening an arc into points destroys exactly the
  information they need: the axis and the angle.
* a **trajectory** - the polyline derived from that primitive, for rendering and for
  consumers that only take waypoints.
* an **envelope** - metric standoff, approach axis, tool state and per-phase speed class.
  No timestamps or velocities: both target planners retime trajectories themselves.

A fold is modelled as a projected swing, not an in-image rotation. A flap's crease lies
*in* the image plane, so rotating the tip by the full angle on screen throws the path off
the image; the real projected path lifts, arcs over and lands inside the opening.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..core.geometry import (
    as_points,
    as_vector,
    bezier,
    distance,
    extreme_point,
    near_region,
    path_length,
    path_span,
    round_points,
    unit,
)
from ..core.settings import MotionSettings, get_settings
from ..models.plan import (
    ApproachAxis,
    ArcPrimitive,
    BilateralGripPrimitive,
    HeightClass,
    LinearPrimitive,
    MotionEnvelope,
    MotionStats,
    Phase,
    PressPrimitive,
    SpeedProfile,
    ToolState,
    Trajectory,
)

Detection = dict[str, Any]

#: Words that identify the intent of a step, checked against the skill first.
OPENING_WORDS = ("open", "lift", "pry", "raise", "unfold", "retrieve", "remove", "pull out")
CLOSING_WORDS = ("close", "fold", "inward", "shut", "seal", "tuck", "press down")
DIRECTION_WORDS: dict[str, tuple[float, float]] = {
    "left": (-1, 0), "right": (1, 0), "up": (0, -1), "upward": (0, -1),
    "down": (0, 1), "downward": (0, 1), "top": (0, -1), "bottom": (0, 1),
    "inward": (0, 0), "outward": (0, 0),
}


@dataclass
class SynthesisContext:
    """Everything synthesis needs that is not the step itself."""

    image_size: tuple[int, int]
    anchor: np.ndarray | None = None
    body_mask: np.ndarray | None = None
    holding_words: Sequence[str] = field(default_factory=lambda: ("hold", "stabilize", "support"))
    settings: MotionSettings | None = None

    def motion_settings(self) -> MotionSettings:
        return self.settings or get_settings().motion


# ------------------------------------------------------------------- intent


def intent_of(step: dict[str, Any], holding_words: Sequence[str]) -> str:
    """Classify a step as hold / open / close / neutral.

    Judged on the skill and interaction, NOT the free-text description: for the task
    "close the box" every description mentions closing, which would otherwise turn the
    holder's stabilising grip into a fold.
    """
    skill = str(step.get("skill") or "").lower()
    if any(word in skill for word in holding_words):
        return "hold"

    text = f"{skill} {str(step.get('interaction') or '').lower()} {str(step.get('motion_type') or '').lower()}"
    if any(word in text for word in CLOSING_WORDS):
        return "close"
    if any(word in text for word in OPENING_WORDS):
        return "open"

    text += " " + " ".join(
        str(step.get(key) or "").lower() for key in ("description", "contact_region", "direction")
    )
    if any(word in text for word in CLOSING_WORDS):
        return "close"
    if any(word in text for word in OPENING_WORDS):
        return "open"
    return "neutral"


# ------------------------------------------------------------------ helpers


def reference_scale(target: Detection | None, image_size: tuple[int, int]) -> float:
    """How far a real motion on this object should travel, in pixels."""
    if target is not None:
        x0, y0, x1, y1 = target["bbox"]
        return max(30.0, 0.45 * min(abs(x1 - x0), abs(y1 - y0)))
    return max(40.0, 0.12 * min(image_size))


def waypoint_count(span: float, target: Detection | None, settings: MotionSettings) -> int:
    """Arc-length based density: long motions get more points than short ones.

    A fixed count under-samples a 400px sweep and over-samples a 40px press.
    """
    if target is not None:
        x0, y0, x1, y1 = target["bbox"]
        reference = max(abs(x1 - x0), abs(y1 - y0)) or 1.0
    else:
        reference = max(image for image in (span, 1.0))
    density = span / (0.02 * reference) if reference else settings.waypoints
    return int(np.clip(round(density), 8, 40))


def resolve_contact(
    step: dict[str, Any],
    target: Detection | None,
    context: SynthesisContext,
    intent: str,
) -> np.ndarray:
    """Where the tool first touches.

    A fold or a pry is applied at the part's FREE OUTER edge - the only place the motion
    can start from - so for those the geometry wins over whatever point was proposed.
    """
    proposed = as_points([step["contact_point"]]) if step.get("contact_point") else []

    if intent in ("open", "close") and target is not None and context.anchor is not None:
        outer = extreme_point(target, context.anchor, farthest=True)
        if outer is not None:
            scale = reference_scale(target, context.image_size)
            if proposed and distance(proposed[0], outer) < 0.25 * scale:
                return proposed[0]
            return outer

    if proposed:
        return proposed[0]

    region = str(step.get("contact_region") or "").lower()
    anchors = (target or {}).get("anchors") or {}
    for words, key in (
        (("top", "upper", "lid"), "top_edge"),
        (("bottom", "lower", "base"), "bottom_edge"),
        (("left",), "left_edge"),
        (("right",), "right_edge"),
    ):
        if any(word in region for word in words) and key in anchors:
            return as_vector(anchors[key])
    if target is not None:
        return as_vector(target["centroid"])
    width, height = context.image_size
    return np.array([width / 2.0, height / 2.0])


def resolve_hinge(
    step: dict[str, Any], target: Detection | None, anchor: np.ndarray | None, contact: np.ndarray
) -> tuple[np.ndarray | None, str]:
    """The crease a part rotates about."""
    proposed = as_points([step["hinge_hint"]]) if step.get("hinge_hint") else []
    if proposed:
        centre = proposed[0]
        # a hinge on top of the contact, or floating off the object, is not a hinge
        if distance(centre, contact) > 8 and near_region(centre, target):
            return centre, "model"
    if target is not None and anchor is not None:
        crease = extreme_point(target, anchor, farthest=False)
        if crease is not None:
            return crease, "derived_from_mask"
        return as_vector(target["centroid"]), "object_centroid"
    return None, "none"


def _side_walls(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Mid-height points on the far left and right of a mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    left_x, right_x = int(xs.min()), int(xs.max())
    low, high = np.percentile(ys, 35), np.percentile(ys, 75)
    band = (ys >= low) & (ys <= high)
    if band.sum() < 10:
        band = np.ones_like(ys, dtype=bool)
    bx, by = xs[band], ys[band]
    left_y = by[bx <= np.percentile(bx, 5)].mean()
    right_y = by[bx >= np.percentile(bx, 95)].mean()
    return np.array([float(left_x), float(left_y)]), np.array([float(right_x), float(right_y)])


class MotionSynthesiser:
    """Builds primitives and their derived polylines."""

    def __init__(self, settings: MotionSettings | None = None) -> None:
        self.settings = settings or get_settings().motion

    # -------------------------------------------------------------- entry

    def build(
        self,
        step: dict[str, Any],
        target: Detection | None,
        context: SynthesisContext,
    ) -> tuple[Any, Trajectory, MotionEnvelope, MotionStats]:
        """Synthesise the geometry for one step."""
        context.settings = context.settings or self.settings
        intent = intent_of(step, context.holding_words)

        if intent == "hold" and target is not None:
            return self._bilateral_grip(step, target, context)
        if intent in ("open", "close") and target is not None and context.anchor is not None:
            return self._fold(step, target, context, intent)
        if str(step.get("motion_type") or "").lower() == "press":
            return self._press(step, target, context)
        return self._linear(step, target, context, intent)

    # ---------------------------------------------------------- primitives

    def _fold(
        self,
        step: dict[str, Any],
        target: Detection,
        context: SynthesisContext,
        intent: str,
    ) -> tuple[ArcPrimitive, Trajectory, MotionEnvelope, MotionStats]:
        """A part rotating about its crease - a flap, a lid, a door."""
        settings = context.motion_settings()
        contact = resolve_contact(step, target, context, intent)
        crease, source = resolve_hinge(step, target, context.anchor, contact)
        if crease is None:
            crease = as_vector(target["centroid"])
            source = "object_centroid"

        radius = float(np.linalg.norm(contact - crease))
        toward_opening = unit(context.anchor - crease)
        heading = toward_opening if intent == "close" else -toward_opening
        end = crease + heading * radius * settings.fold_foreshorten

        angle = self._angle_of(step, default=90.0)
        cross = float(np.cross(contact - crease, end - crease))
        sense = "ccw" if cross > 0 else "cw"

        # crease as a short axis segment, perpendicular to the fold direction
        axis_dir = unit(np.array([-heading[1], heading[0]]))
        half = max(radius * 0.35, 12.0)
        hinge_line = [crease - axis_dir * half, crease + axis_dir * half]

        primitive = ArcPrimitive(
            hinge=round_points(hinge_line, context.image_size),
            angle_deg=angle,
            sense=sense,
            radius_px=round(radius, 1),
            axis_depth_hint="on_object_rim",
        )

        # projected swing: lift away from the crease, then settle over the opening
        midpoint = (contact + end) / 2.0
        control = midpoint + unit(midpoint - crease) * radius * settings.fold_lift
        count = waypoint_count(distance(contact, end), target, settings)
        manipulation = bezier(contact, control, end, count)

        trajectory, envelope = self._assemble(
            contact=[contact],
            manipulation=manipulation,
            target=target,
            context=context,
            approach_axis=ApproachAxis.SURFACE_NORMAL,
            tool_states={
                Phase.APPROACH.value: ToolState.OPEN,
                Phase.CONTACT.value: ToolState.CLOSING,
                Phase.MANIPULATION.value: ToolState.ENGAGED,
                Phase.RELEASE.value: ToolState.OPEN,
                Phase.RETRACT.value: ToolState.OPEN,
            },
            manipulation_height=HeightClass.ABOVE_SURFACE,
        )
        stats = self._stats(
            trajectory,
            notes={
                "model": "projected fold about the crease",
                "intent": intent,
                "hinge_source": source,
                "hinge": [round(float(crease[0]), 1), round(float(crease[1]), 1)],
                "contact_anchor": "outer free edge of the part",
            },
        )
        return primitive, trajectory, envelope, stats

    def _bilateral_grip(
        self, step: dict[str, Any], target: Detection, context: SynthesisContext
    ) -> tuple[BilateralGripPrimitive, Trajectory, MotionEnvelope, MotionStats]:
        """A hold is two opposing contacts closing on the object, not a path across it."""
        settings = context.motion_settings()
        anchors = target.get("anchors") or {}
        width = abs(target["bbox"][2] - target["bbox"][0])
        height = abs(target["bbox"][3] - target["bbox"][1])
        squeeze_px = min(settings.grip_squeeze_ratio * width, settings.grip_squeeze_max_px)
        axis = "horizontal"
        surface = "object_bounds"

        walls = _side_walls(context.body_mask) if context.body_mask is not None else None
        if walls is not None:
            left, right = walls
            surface = "object_body"  # parts excluded, so the jaws land on real walls
        elif width >= height and "left_edge" in anchors and "right_edge" in anchors:
            left, right = as_vector(anchors["left_edge"]), as_vector(anchors["right_edge"])
        elif "top_edge" in anchors and "bottom_edge" in anchors:
            left, right = as_vector(anchors["top_edge"]), as_vector(anchors["bottom_edge"])
            axis = "vertical"
            squeeze_px = min(settings.grip_squeeze_ratio * height, settings.grip_squeeze_max_px)
        else:
            centre = as_vector(target["centroid"])
            left, right = centre - np.array([width / 2, 0]), centre + np.array([width / 2, 0])

        primitive = BilateralGripPrimitive(
            contacts=round_points([left, right], context.image_size),
            close_by_px=round(float(squeeze_px), 1),
            grip_axis=axis,
            surface=surface,
        )

        inward = unit(right - left) * squeeze_px
        standoff = max(width, height) * 0.35
        trajectory = Trajectory(
            approach=round_points([left - inward / max(np.linalg.norm(inward), 1e-6) * standoff, left], context.image_size),
            contact=round_points([left, right], context.image_size),
            manipulation=round_points([left, left + inward, right - inward, right], context.image_size),
            release=round_points([right], context.image_size),
            retract=round_points(
                [right + inward / max(np.linalg.norm(inward), 1e-6) * standoff], context.image_size
            ),
            derived_from="primitive",
            height_classes={
                Phase.APPROACH.value: HeightClass.FREE_SPACE,
                Phase.CONTACT.value: HeightClass.ON_SURFACE,
                Phase.MANIPULATION.value: HeightClass.ON_SURFACE,
                Phase.RETRACT.value: HeightClass.FREE_SPACE,
            },
        )
        envelope = MotionEnvelope(
            standoff_m=get_settings().motion.approach_standoff * 0.10,
            retract_m=0.10,
            approach_axis=ApproachAxis.SURFACE_NORMAL,
            tool_state={
                Phase.APPROACH.value: ToolState.OPEN,
                Phase.CONTACT.value: ToolState.CLOSING,
                Phase.MANIPULATION.value: ToolState.CLOSED,
                Phase.RELEASE.value: ToolState.OPEN,
                Phase.RETRACT.value: ToolState.OPEN,
            },
            contact_force_n=None,
        )
        stats = self._stats(
            trajectory,
            notes={"model": "bilateral grip", "grip_surface": surface, "intent": "hold"},
            span_override=float(np.linalg.norm(right - left)),
        )
        return primitive, trajectory, envelope, stats

    def _press(
        self, step: dict[str, Any], target: Detection | None, context: SynthesisContext
    ) -> tuple[PressPrimitive, Trajectory, MotionEnvelope, MotionStats]:
        """A short guarded motion into a surface - a button, a seal, a stabilising push."""
        settings = context.motion_settings()
        contact = resolve_contact(step, target, context, "neutral")
        scale = reference_scale(target, context.image_size)
        direction = self._direction(step, target, contact, context)
        depth = scale * 0.35

        primitive = PressPrimitive(
            at=round_points([contact], context.image_size)[0],
            direction=[round(float(direction[0]), 3), round(float(direction[1]), 3)],
            depth_px=round(float(depth), 1),
        )
        manipulation = [contact + direction * depth * t for t in np.linspace(0, 1, 5)]
        trajectory, envelope = self._assemble(
            contact=[contact],
            manipulation=manipulation,
            target=target,
            context=context,
            approach_axis=ApproachAxis.SURFACE_NORMAL,
            tool_states={
                Phase.CONTACT.value: ToolState.CLOSED,
                Phase.MANIPULATION.value: ToolState.ENGAGED,
            },
            manipulation_height=HeightClass.ON_SURFACE,
        )
        envelope.phase_profile[Phase.MANIPULATION.value] = SpeedProfile.GUARDED_SLOW
        stats = self._stats(trajectory, notes={"model": "press", "intent": "neutral"})
        return primitive, trajectory, envelope, stats

    def _linear(
        self,
        step: dict[str, Any],
        target: Detection | None,
        context: SynthesisContext,
        intent: str,
    ) -> tuple[LinearPrimitive, Trajectory, MotionEnvelope, MotionStats]:
        """Straight translation - push, pull, move, insert."""
        settings = context.motion_settings()
        contact = resolve_contact(step, target, context, intent)
        scale = reference_scale(target, context.image_size)
        direction = self._direction(step, target, contact, context)
        end = contact + direction * scale

        primitive = LinearPrimitive(
            start=round_points([contact], context.image_size)[0],
            end=round_points([end], context.image_size)[0],
            length_px=round(float(np.linalg.norm(end - contact)), 1),
        )
        count = waypoint_count(float(np.linalg.norm(end - contact)), target, settings)
        manipulation = [contact + (end - contact) * t for t in np.linspace(0, 1, count)]
        trajectory, envelope = self._assemble(
            contact=[contact],
            manipulation=manipulation,
            target=target,
            context=context,
            approach_axis=ApproachAxis.SURFACE_NORMAL,
            tool_states={
                Phase.CONTACT.value: ToolState.CLOSING,
                Phase.MANIPULATION.value: ToolState.ENGAGED,
            },
            manipulation_height=HeightClass.ABOVE_SURFACE,
        )
        stats = self._stats(trajectory, notes={"model": "linear", "intent": intent})
        return primitive, trajectory, envelope, stats

    # ------------------------------------------------------------ assembly

    def _assemble(
        self,
        contact: list[np.ndarray],
        manipulation: list[np.ndarray],
        target: Detection | None,
        context: SynthesisContext,
        approach_axis: ApproachAxis,
        tool_states: dict[str, ToolState],
        manipulation_height: HeightClass,
    ) -> tuple[Trajectory, MotionEnvelope]:
        """Wrap a manipulation path with approach, release and retract."""
        settings = context.motion_settings()
        scale = reference_scale(target, context.image_size)
        origin = context.anchor if context.anchor is not None else (
            as_vector(target["centroid"]) if target is not None else None
        )
        start = contact[0]
        outward = (
            unit(start - origin)
            if origin is not None and distance(start, origin) > 5
            else np.array([0.0, -1.0])
        )

        approach = [start + outward * scale * f for f in (settings.approach_standoff, 0.6, 0.25)]
        end = manipulation[-1] if manipulation else start
        retract = [end + outward * scale * f for f in (0.4, settings.retract_standoff)]

        trajectory = Trajectory(
            approach=round_points(approach, context.image_size),
            contact=round_points(contact, context.image_size),
            manipulation=round_points(manipulation, context.image_size),
            release=round_points([end], context.image_size),
            retract=round_points(retract, context.image_size),
            derived_from="primitive",
            height_classes={
                Phase.APPROACH.value: HeightClass.FREE_SPACE,
                Phase.CONTACT.value: HeightClass.ON_SURFACE,
                Phase.MANIPULATION.value: manipulation_height,
                Phase.RELEASE.value: HeightClass.ABOVE_SURFACE,
                Phase.RETRACT.value: HeightClass.FREE_SPACE,
            },
        )
        envelope = MotionEnvelope(approach_axis=approach_axis)
        envelope.tool_state = {phase: state for phase, state in tool_states.items()}
        return trajectory, envelope

    # --------------------------------------------------------------- stats

    def _stats(
        self,
        trajectory: Trajectory,
        notes: dict[str, Any],
        span_override: float | None = None,
    ) -> MotionStats:
        points = trajectory.manipulation
        span = span_override if span_override is not None else path_span(points)
        return MotionStats(
            waypoints=len(points),
            path_px=round(path_length(points), 1),
            span_px=round(float(span), 1),
            degenerate=False,
            source="synthesized",
            notes=notes,
        )

    # ------------------------------------------------------------ direction

    @staticmethod
    def _angle_of(step: dict[str, Any], default: float) -> float:
        try:
            angle = abs(float(step.get("estimated_angle_deg")))
        except (TypeError, ValueError):
            return default
        return angle if 10 <= angle <= 180 else default

    @staticmethod
    def _direction(
        step: dict[str, Any],
        target: Detection | None,
        contact: np.ndarray,
        context: SynthesisContext,
    ) -> np.ndarray:
        """Translation direction from the model's words, falling back to geometry."""
        text = f"{str(step.get('direction') or '').lower()} {str(step.get('interaction') or '').lower()}"
        for word, vector in DIRECTION_WORDS.items():
            if word in text and any(vector):
                return unit(np.array(vector, dtype=float))

        goal = context.anchor if context.anchor is not None else (
            as_vector(target["centroid"]) if target is not None else None
        )
        if goal is not None and distance(goal, contact) > 5:
            toward = unit(goal - contact)
            outward = "outward" in text or "pull" in text or "out" in text
            return -toward if outward else toward
        return np.array([0.0, -1.0])
