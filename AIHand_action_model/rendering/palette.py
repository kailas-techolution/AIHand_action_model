"""Colour assignment.

Colours are assigned by ROLE, not by hardcoded actor names, so a different robot profile
still renders sensibly: whoever holds the object gets the cool colour, the arms that
manipulate parts get distinct warm colours, in profile order.
"""

from __future__ import annotations

from typing import Iterable

Colour = tuple[int, int, int]

HOLDER_COLOURS: tuple[Colour, ...] = ((34, 211, 238), (56, 189, 248))
MANIPULATOR_COLOURS: tuple[Colour, ...] = ((245, 158, 11), (168, 85, 247), (236, 72, 153), (132, 204, 22))
FALLBACK: Colour = (248, 250, 252)

#: Distinct colours for detected objects, independent of actors.
OBJECT_PALETTE: tuple[Colour, ...] = (
    (239, 68, 68), (34, 197, 94), (59, 130, 246), (245, 158, 11),
    (168, 85, 247), (20, 184, 166), (236, 72, 153), (132, 204, 22),
)


def actor_colours(profile=None, seen: Iterable[str | None] = ()) -> dict[str, Colour]:
    """Stable colour per actor id."""
    colours: dict[str, Colour] = {}
    if profile is not None:
        for index, actor in enumerate(profile.holders()):
            colours[actor.id] = HOLDER_COLOURS[index % len(HOLDER_COLOURS)]
        for index, actor in enumerate(profile.manipulators()):
            colours[actor.id] = MANIPULATOR_COLOURS[index % len(MANIPULATOR_COLOURS)]

    # anything the profile did not describe still needs a stable colour
    extras = [a for a in dict.fromkeys(x for x in seen if x) if a not in colours]
    for index, actor_id in enumerate(extras):
        colours[actor_id] = MANIPULATOR_COLOURS[
            (len(colours) + index) % len(MANIPULATOR_COLOURS)
        ]
    return colours
