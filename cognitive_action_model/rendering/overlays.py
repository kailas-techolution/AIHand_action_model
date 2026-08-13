"""Rendering.

Four views, because different questions need different pictures: what was detected, what
was segmented, what the robot will do, and all of it at once.

Trajectory legend: dashed = approach and retract, ring = contact, solid with an arrowhead
= manipulation, square = release, yellow cross = the hinge the arc turns about. The hinge
drawn is the one synthesis actually used, not whatever the model guessed - showing the
rejected guess was actively misleading.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.geometry import as_points
from ..core.workspace import RunWorkspace
from ..embodiment.profile import EmbodimentProfile
from ..core.logging import get_logger
from .palette import OBJECT_PALETTE, actor_colours

log = get_logger("rendering")

Detection = dict[str, Any]


def _as_dict(step: Any) -> dict[str, Any]:
    """Accept both ActionStep models and plain dicts."""
    if hasattr(step, "model_dump"):
        return step.model_dump(mode="python")
    return dict(step)


def _font(size: int = 16) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _label(
    draw: ImageDraw.ImageDraw,
    xy: Sequence[float],
    text: str,
    colour: tuple,
    font: Any,
    placed: list | None = None,
    bounds: tuple[int, int] | None = None,
) -> tuple[float, float, float, float]:
    """Draw a label, nudging it vertically until it does not cover another one."""
    x, y = xy
    width = draw.textlength(text, font=font)
    if bounds:
        x = max(2.0, min(x, bounds[0] - width - 6))

    step = font.size + 8
    candidates = [y] + [y + sign * i * step for i in range(1, 14) for sign in (1, -1)]
    box = draw.textbbox((x, y), text, font=font)
    for candidate_y in candidates:
        if bounds and (candidate_y < 2 or candidate_y + font.size > bounds[1] - 2):
            continue
        candidate = draw.textbbox((x, candidate_y), text, font=font)
        if not placed or not any(_overlaps(candidate, other) for other in placed):
            box, y = candidate, candidate_y
            break

    draw.rectangle([box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3], fill=(15, 23, 42, 220))
    draw.text((x, y), text, fill=colour, font=font)
    if placed is not None:
        placed.append(box)
    return box


def _dashed(draw, points, colour, width=3, dash=12, gap=8) -> None:
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length < 1:
            continue
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        position = 0.0
        while position < length:
            end = min(position + dash, length)
            draw.line(
                [x0 + ux * position, y0 + uy * position, x0 + ux * end, y0 + uy * end],
                fill=colour,
                width=width,
            )
            position = end + gap


def _arrow(draw, start, end, colour, size=14) -> None:
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    for offset in (2.6, -2.6):
        draw.line(
            [end[0], end[1], end[0] + size * math.cos(angle + offset),
             end[1] + size * math.sin(angle + offset)],
            fill=colour,
            width=4,
        )


def _dot(draw, point, colour, radius=6) -> None:
    x, y = point
    draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                 fill=colour, outline=(15, 23, 42), width=2)


# ----------------------------------------------------------------- overlays


def detections_overlay(image: Image.Image, detections: list[Detection], profile=None) -> Image.Image:
    """Detector boxes with labels and confidence."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _font(max(14, canvas.width // 70))
    placed: list = []
    for index, detection in enumerate(detections):
        colour = OBJECT_PALETTE[index % len(OBJECT_PALETTE)]
        x0, y0, x1, y1 = detection["bbox"]
        draw.rectangle([x0, y0, x1, y1], outline=colour, width=3)
        _label(
            draw,
            (x0 + 4, max(2, y0 - font.size - 8)),
            f"{detection['label']} {detection['score']:.2f}",
            colour,
            font,
            placed,
            canvas.size,
        )
    return canvas


def masks_overlay(image: Image.Image, detections: list[Detection], alpha: float = 0.45) -> Image.Image:
    """Segmentation masks with contours and centroids."""
    base = np.array(image.convert("RGB")).astype(np.float32)
    tinted = base.copy()
    for index, detection in enumerate(detections):
        mask = detection.get("mask")
        if mask is None:
            continue
        colour = np.array(OBJECT_PALETTE[index % len(OBJECT_PALETTE)], dtype=np.float32)
        tinted[mask] = tinted[mask] * (1 - alpha) + colour * alpha

    canvas = Image.fromarray(tinted.astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    font = _font(max(14, canvas.width // 70))
    placed: list = []
    for index, detection in enumerate(detections):
        colour = OBJECT_PALETTE[index % len(OBJECT_PALETTE)]
        polygon = detection.get("polygon") or []
        if len(polygon) >= 2:
            draw.line([tuple(p) for p in polygon] + [tuple(polygon[0])], fill=colour, width=3)
        centroid = detection.get("centroid")
        if centroid:
            _dot(draw, centroid, colour, radius=5)
            _label(draw, (centroid[0] + 8, centroid[1] - 8), detection["label"], colour, font,
                   placed, canvas.size)
    return canvas


def plan_overlay(
    image: Image.Image,
    steps: Iterable[Any],
    detections: list[Detection] | None = None,
    profile: EmbodimentProfile | None = None,
) -> Image.Image:
    """Planned motion, coloured per actor."""
    steps = [_as_dict(s) for s in steps]
    colours = actor_colours(profile, [s.get("actor") for s in steps])

    canvas = image.convert("RGB").copy()
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(max(14, canvas.width // 75))
    placed: list = [(0, 0, 210, 30 + font.size * 3)]  # keep clear of the legend

    for detection in detections or []:
        polygon = detection.get("polygon") or []
        if len(polygon) >= 2:
            draw.line([tuple(p) for p in polygon] + [tuple(polygon[0])],
                      fill=(148, 163, 184, 140), width=2)

    for step in steps:
        colour = colours.get(step.get("actor"), (248, 250, 252))
        trajectory = step.get("trajectory") or {}
        approach = as_points(trajectory.get("approach"))
        contact = as_points(trajectory.get("contact"))
        manipulation = as_points(trajectory.get("manipulation"))
        release = as_points(trajectory.get("release"))
        retract = as_points(trajectory.get("retract"))

        if len(approach) >= 2:
            _dashed(draw, approach, colour + (200,), width=3)
        if approach and contact:
            _dashed(draw, [approach[-1], contact[0]], colour + (200,), width=3)

        chain = contact[:1] + manipulation
        if len(chain) >= 2:
            draw.line([tuple(p) for p in chain], fill=colour + (255,), width=6, joint="curve")
            for point in manipulation:
                _dot(draw, point, colour + (255,), radius=4)
            _arrow(draw, chain[-2], chain[-1], colour + (255,))

        for point in contact:
            _dot(draw, point, colour + (255,), radius=9)
            draw.ellipse([point[0] - 14, point[1] - 14, point[0] + 14, point[1] + 14],
                         outline=colour + (255,), width=2)
        for point in release:
            draw.rectangle([point[0] - 7, point[1] - 7, point[0] + 7, point[1] + 7],
                           outline=colour + (255,), width=3)

        tail = manipulation or contact or approach
        if retract and tail:
            _dashed(draw, [tail[-1]] + retract, colour + (150,), width=2, dash=8, gap=10)

        for hinge in _hinge_points(step):
            draw.line([hinge[0] - 9, hinge[1] - 9, hinge[0] + 9, hinge[1] + 9],
                      fill=(250, 204, 21, 255), width=3)
            draw.line([hinge[0] - 9, hinge[1] + 9, hinge[0] + 9, hinge[1] - 9],
                      fill=(250, 204, 21, 255), width=3)

        anchor = (contact or manipulation or approach or [None])[0]
        if anchor is not None:
            _label(
                draw,
                (anchor[0] + 16, anchor[1] + 10),
                f"S{step.get('step', '?')} {step.get('actor', '?')} - {step.get('skill', '')}",
                colour + (255,),
                font,
                placed,
                canvas.size,
            )

    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    return _legend(canvas, steps, colours, font)


def _hinge_points(step: dict[str, Any]) -> list[Sequence[float]]:
    """The hinge synthesis actually used, preferring the primitive over any hint."""
    primitive = step.get("primitive") or {}
    if primitive.get("type") == "arc" and primitive.get("hinge"):
        points = as_points(primitive["hinge"])
        return [points[len(points) // 2]] if points else []
    notes = ((step.get("motion") or {}).get("notes")) or {}
    if notes.get("hinge"):
        return as_points([notes["hinge"]])
    return []


def _legend(canvas: Image.Image, steps, colours: dict[str, tuple], font) -> Image.Image:
    actors = [a for a in colours if any(s.get("actor") == a for s in steps)]
    if not actors:
        return canvas
    draw = ImageDraw.Draw(canvas)
    line_height = font.size + 10
    width = int(max(font.getlength(a) for a in actors)) + 46
    height = line_height * len(actors) + 10
    draw.rectangle([8, 8, 8 + width, 8 + height], fill=(15, 23, 42))
    for index, actor in enumerate(actors):
        y = 13 + index * line_height
        draw.rectangle([16, y + 4, 34, y + font.size], fill=colours[actor])
        draw.text((42, y), actor, fill=(226, 232, 240), font=font)
    return canvas


def composite_overlay(image, detections, steps, profile=None) -> Image.Image:
    """Masks and motion together. Boxes are left out - stacked rectangles bury the paths."""
    canvas = masks_overlay(image, detections, alpha=0.3)
    return plan_overlay(canvas, steps, detections=None, profile=profile)


def render_all(
    image: Image.Image,
    detections: list[Detection],
    steps: Iterable[Any],
    workspace: RunWorkspace,
    profile: EmbodimentProfile | None = None,
) -> dict[str, Path]:
    """Render every view into the run's workspace. One failure never blocks the rest."""
    steps = list(steps)
    jobs: list[tuple[str, str, Any, str]] = []
    if detections:
        jobs.append(("detections", "perception", lambda: detections_overlay(image, detections, profile),
                     "open-vocabulary detections"))
        jobs.append(("masks", "perception", lambda: masks_overlay(image, detections),
                     "segmentation masks and centroids"))
    if steps:
        jobs.append(("trajectory", "plan", lambda: plan_overlay(image, steps, detections, profile),
                     "planned motion per actor"))
    if detections and steps:
        jobs.append(("composite", "plan", lambda: composite_overlay(image, detections, steps, profile),
                     "masks and motion combined"))

    written: dict[str, Path] = {}
    for name, section, render, description in jobs:
        try:
            log.debug(f"rendering {name}")
            canvas = render()
            written[name] = workspace.save_image(name, section, f"{name}.png", canvas, description)
            log.debug(f"wrote {name}")
        except Exception as exc:
            # one failed view must never cost the caller the others
            log.warning(f"could not render '{name}': {type(exc).__name__}: {exc}")
    return written
