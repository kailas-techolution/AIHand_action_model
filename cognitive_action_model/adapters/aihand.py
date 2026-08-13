"""AIHand output format.

AIHand's backend stores task breakdowns as a ``RecipeModel``
(``Database/v2/models/recipe_models.py``) and returns them inside a
``{"status": "success", "data": ...}`` envelope. This adapter emits exactly that shape so
a plan can be handed straight to the existing consumer.

``skill_ref_id`` is deliberately ``None`` on every step. That field points into AIHand's
learned-skill collection, whose ids this service has no knowledge of; the executor
resolves them. Emitting a guess would be worse than emitting nothing.

The richer CAM-native detail - primitives, trajectories, envelopes, grounding, safety -
travels alongside under its own key. AIHand can ignore it; anything that wants the
geometry has it without a second call.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..models.plan import ActionPlan, ActionStep
from .base import OutputAdapter

#: Skill names map to the short verb vocabulary the recipe schema expects.
VERB_OVERRIDES = {
    "stabilize": "stabilize",
    "stabilise": "stabilize",
    "fold_flap": "fold",
    "open_flap": "open",
    "close_flap": "close",
    "press_button": "press",
    "activate_switch": "press",
    "engage": "grasp",
    "retrieve": "pick",
}


def action_verb(skill: str | None) -> str:
    """Reduce an ontology skill to the recipe's verb, e.g. SECONDARY_FOLD_FLAP -> fold."""
    if not skill:
        return "other"
    text = skill.lower()
    for prefix in ("primary_", "secondary_", "coordination_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if text in VERB_OVERRIDES:
        return VERB_OVERRIDES[text]
    for key, verb in VERB_OVERRIDES.items():
        if text.startswith(key):
            return verb
    return text.split("_")[0] or "other"


def step_text(step: ActionStep) -> str:
    """Human-readable instruction, the way the recipe schema wants it."""
    if step.description:
        return step.description
    target = step.target or "the object"
    region = f" ({step.contact_region})" if step.contact_region else ""
    return f"{action_verb(step.skill).capitalize()} {target}{region}"


def group_steps(steps: list[ActionStep]) -> dict[int, list[ActionStep]]:
    """Split the sequence into execution groups.

    A new group starts whenever a step depends on something already inside the current
    group: that dependency is precisely the point where parallel work must stop.
    """
    groups: dict[int, list[ActionStep]] = {}
    group_number = 1
    current: set[int] = set()
    for step in steps:
        if any(dependency in current for dependency in step.depends_on) and current:
            group_number += 1
            current = set()
        groups.setdefault(group_number, []).append(step)
        current.add(step.step)
    return groups


def group_title(steps: list[ActionStep]) -> str:
    """Name a group after its dominant action and target."""
    if not steps:
        return "Steps"
    verbs = [action_verb(s.skill) for s in steps]
    dominant = max(set(verbs), key=verbs.count)
    targets = [s.target for s in steps if s.target]
    target = targets[0] if len(set(targets)) == 1 else (targets[0].split()[0] if targets else "object")
    return f"{dominant.capitalize()} the {target}"


class AIHandAdapter(OutputAdapter):
    """Formats a plan as an AIHand recipe."""

    name = "aihand"

    def format(self, plan: ActionPlan, context: dict[str, Any]) -> dict[str, Any]:
        groups = group_steps(plan.steps)
        detections = context.get("detections") or []
        detected_labels = [d.get("label") for d in detections if d.get("label")]
        executable = sum(1 for s in plan.steps if s.executable_2d)
        timings = context.get("timings") or {}

        recipe_steps: list[dict[str, Any]] = []
        for group_number, members in groups.items():
            for sequence, step in enumerate(members, start=1):
                required = [x for x in {step.target, step.contact_region} if x]
                recipe_steps.append(
                    {
                        "step_number": step.step,
                        "text": step_text(step),
                        "action_type": action_verb(step.skill),
                        "target_object": step.target,
                        "group_number": group_number,
                        "sequence_in_group": sequence,
                        "required_objects": required,
                        "model_available": True,
                        "can_execute": bool(step.executable_2d and not plan.safety.blockers),
                        "skill_ref_id": None,  # resolved by AIHand's executor, not by us
                    }
                )

        recipe = {
            "action_string": context.get("task") or plan.task,
            "title": (context.get("task") or plan.task or "").strip().capitalize(),
            "overall_feasibility": bool(
                plan.feasibility.possible and plan.safety.executable_in_2d
            ),
            "execution_summary": {
                "total_steps": len(plan.steps),
                "executable_steps": executable,
                "source": "cognitive_action_model",
                "total_groups": len(groups),
                "processing_time_sec": float(timings.get("total_seconds") or 0.0),
            },
            "group_titles": {number: group_title(members) for number, members in groups.items()},
            "group_constraints": [
                {
                    "group_number": number,
                    "prerequisites": sorted(
                        {
                            plan.step_by_number(d).target
                            for step in members
                            for d in step.depends_on
                            if plan.step_by_number(d) and plan.step_by_number(d).target
                        }
                    ),
                    "violation_message": None,
                }
                for number, members in groups.items()
            ],
            "steps": recipe_steps,
            "total_missing_objects": list(plan.feasibility.missing),
            "available_objects_detected": detected_labels,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        return {
            "status": "success",
            "data": {
                "recipe": recipe,
                # everything the recipe schema has no room for
                "cognitive_action_model": {
                    "run_id": context.get("run_id"),
                    "mode": context.get("mode"),
                    "embodiment": context.get("embodiment"),
                    "coordinate_frame": plan.coordinate_frame,
                    "image_size": plan.image_size,
                    "coordination": plan.coordination.model_dump(mode="json"),
                    "safety": plan.safety.model_dump(mode="json"),
                    "steps": [
                        {
                            "step": s.step,
                            "actor": s.actor,
                            "skill": s.skill,
                            "tool": s.tool,
                            "target": s.target,
                            "contact_region": s.contact_region,
                            "primitive": s.primitive.model_dump(mode="json") if s.primitive else None,
                            "trajectory": s.trajectory.model_dump(mode="json"),
                            "envelope": s.envelope.model_dump(mode="json"),
                            "grounding": s.grounding.model_dump(mode="json"),
                            "termination": s.termination,
                            "depends_on": s.depends_on,
                        }
                        for s in plan.steps
                    ],
                    "detections": detections,
                    "timings": timings,
                },
            },
        }
