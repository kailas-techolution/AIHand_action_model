"""Normalisation and safety.

Two jobs. First, repair what the model got structurally wrong - it invents actors and
tools that the robot does not have, and a downstream executor has nothing to dispatch
those to. Second, decide what must be true before anything moves, and say plainly when
it is not.

The safety posture is deliberate: a step whose target perception could not localise is a
blocker, not a warning, and 3D execution is always blocked because image-plane pixels
are not robot coordinates until depth and calibration resolve them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..embodiment.profile import EmbodimentProfile
from ..models.plan import ActionPlan, ActionStep, SafetyReport
from .grounding import anchor_centroid, normalise

Detection = dict[str, Any]


def normalise_actor(
    step: dict[str, Any], profile: EmbodimentProfile, anchor: np.ndarray | None
) -> str | None:
    """Map an invented actor onto one the robot actually has.

    Models reliably invent a 'secondary_front' for the front flap of a box. Reassign by
    which side the contact lies on, and record what was asked for.
    """
    actor = normalise(step.get("actor")).replace(" ", "_")
    if actor in profile.actor_ids:
        step["actor"] = actor
        return None

    requested = step.get("actor")
    manipulators = profile.manipulators()
    if manipulators and (actor.startswith("second") or "arm" in actor or "manipulator" in actor):
        contact = step.get("contact_point") or []
        resolved = manipulators[0].id
        if anchor is not None and len(contact) >= 2:
            side = "left" if float(contact[0]) < float(anchor[0]) else "right"
            resolved = profile.actor_for_side(side) or resolved
        elif "right" in actor:
            resolved = profile.actor_for_side("right") or resolved
    else:
        holders = profile.holders()
        resolved = holders[0].id if holders else profile.actor_ids[0]

    step["actor"] = resolved
    step["actor_as_planned"] = requested
    return requested


def normalise_tool(step: dict[str, Any], profile: EmbodimentProfile) -> str | None:
    """Invented tool names become the acting arm's real default tool."""
    tool = step.get("tool")
    if tool in profile.tools:
        return None
    fallback = profile.default_tool_for(step.get("actor", ""))
    if not fallback:
        return None
    step["tool_as_planned"] = tool
    step["tool"] = fallback
    return tool


def build_safety(
    plan: ActionPlan, detections: list[Detection], profile: EmbodimentProfile
) -> SafetyReport:
    """What must hold before execution, and what merely deserves attention."""
    blockers: list[str] = []
    warnings: list[str] = []
    steps = plan.steps

    if not steps:
        blockers.append("Plan contains no action steps.")
    if not detections:
        blockers.append("Perception returned no detections; every coordinate would be a guess.")

    ungrounded = [s.step for s in steps if s.grounding.status.value != "grounded"]
    if ungrounded:
        blockers.append(
            f"Step(s) {ungrounded} have no perception match - target not localised, do not execute."
        )

    assignments = plan.coordination.assignments
    if steps and assignments and not any(a.involved for a in assignments.values()):
        blockers.append(
            "No actor was assigned a role, so nothing would move - check the feasibility block."
        )
    if steps and all("IDLE" in str(s.skill).upper() for s in steps):
        blockers.append("Every step is an IDLE action; there is nothing to execute.")

    if plan.feasibility.possible is False:
        blockers.append(
            "The task is reported not feasible in this scene: "
            + (plan.feasibility.reason or "no reason given")
        )
    if plan.feasibility.missing:
        warnings.append("Not visible in the image: " + ", ".join(map(str, plan.feasibility.missing)))

    if isinstance(plan.confidence, (int, float)) and plan.confidence < 0.5:
        warnings.append(f"Model confidence {plan.confidence} is low; verify before executing.")

    known_skills = profile.all_skills
    for step in steps:
        if step.skill and step.skill not in known_skills:
            warnings.append(
                f"Step {step.step} uses skill '{step.skill}', which is not in the ontology - "
                f"the executor has nothing to dispatch it to."
            )
        if step.tool_as_planned:
            warnings.append(
                f"Step {step.step} named tool '{step.tool_as_planned}', which is not in the "
                f"manifest - using '{step.tool}' for that arm instead."
            )
        if step.actor_as_planned:
            warnings.append(
                f"Step {step.step} asked for actor '{step.actor_as_planned}', which this robot "
                f"does not have - reassigned to '{step.actor}'."
            )
        if step.motion.degenerate:
            warnings.append(
                f"Step {step.step} ({step.skill}) has a degenerate path "
                f"(span {step.motion.span_px}px) - too small to be a real motion."
            )

    warnings.extend(_doctrine_warnings(steps, detections, profile))

    return SafetyReport(
        executable_in_2d=not blockers,
        executable_in_3d=False,
        blockers=blockers,
        warnings=warnings,
    )


def _doctrine_warnings(
    steps: list[ActionStep], detections: list[Detection], profile: EmbodimentProfile
) -> list[str]:
    """Enforce the profile's division of labour: holders hold, manipulators work parts."""
    notes: list[str] = []
    holder_ids = {a.id for a in profile.holders()}
    holding = any(s.actor in holder_ids and profile.is_holding_skill(s.skill) for s in steps)

    for step in steps:
        touches_part = any(
            word in normalise(f"{step.target} {step.contact_region} {step.skill}")
            for word in profile.part_words
        )
        if step.actor not in holder_ids or not touches_part:
            continue
        if profile.is_holding_skill(step.skill):
            continue
        notes.append(
            f"Step {step.step}: a holder is manipulating a part "
            f"('{step.contact_region or step.target}')"
            + (
                " while also holding the object - one mechanism cannot hold and work at once, "
                "so this belongs to a manipulator arm."
                if holding
                else " - part manipulation is normally a manipulator's job."
            )
        )

    anchor = anchor_centroid(detections)
    if anchor is None:
        return notes
    for step in steps:
        actor = profile.actor(step.actor)
        centroid = step.grounding.centroid
        if actor is None or actor.side not in ("left", "right") or not centroid:
            continue
        on_left = centroid[0] < float(anchor[0])
        if actor.side == "left" and not on_left:
            notes.append(
                f"Step {step.step}: the left arm is assigned a part on the right of the object - "
                f"check reachability or swap arms."
            )
        elif actor.side == "right" and on_left:
            notes.append(
                f"Step {step.step}: the right arm is assigned a part on the left of the object - "
                f"check reachability or swap arms."
            )
    return notes
