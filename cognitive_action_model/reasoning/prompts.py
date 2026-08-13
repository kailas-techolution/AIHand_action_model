"""Prompt construction.

Two design decisions here carry most of the system's speed and reliability.

**The model does not emit coordinates.** Measured over 34 real runs, per-phase trajectory
arrays were 48% of all generated tokens and 100% of them were discarded, because motion
synthesis rebuilds the geometry from segmentation masks. An output token costs ~95x a
prompt token, so removing them cut the action pass from 30-81s to ~14s with no loss of
quality. The model supplies semantics and a single contact point; geometry comes from
the masks.

**Coordination comes before the scene.** The understanding pass used to hit its token cap
in 19 of 34 runs, and because ``coordination`` was serialised last, the truncation landed
inside it and silently dropped an actor's assignment. Ordering it first makes the most
important block the one that always survives.

Everything robot-specific comes from the :class:`EmbodimentProfile`; no prompt in this
module names a particular machine.
"""

from __future__ import annotations

import json
from typing import Any

from ..embodiment.profile import EmbodimentProfile

#: Seeds the assistant turn so the model cannot answer with an empty action list.
ACTION_PREFILL = '{\n  "actions": [\n    {\n      "step": 1,\n      "actor": "'

JSON_RULES = """OUTPUT RULES
- Return ONLY valid JSON. No markdown fences, no commentary before or after.
- Use double quotes for every key and string.
- If something cannot be determined from the image, say so in the JSON and lower the confidence."""


def _coordinate_rules(width: int, height: int) -> str:
    return f"""COORDINATE SYSTEM
Image pixels only. Origin (0,0) is the top-left corner, x increases right, y increases down.
The image is {width} x {height} pixels. Never invent world XYZ - depth and camera-to-robot
calibration are applied downstream."""


# --------------------------------------------------------------- understanding


def understanding_schema(profile: EmbodimentProfile) -> dict[str, Any]:
    """Schema for the first pass. Coordination first - see the module docstring."""
    assignments = {
        actor.id: {
            "involved": True,
            "role": "a skill name, or null",
            "tool": "a tool id from the manifest, or null",
            "target": "object name",
            "contact_region": "TEXT naming the part to touch. Never coordinates.",
            "why": "one short sentence",
        }
        for actor in profile.actors
    }
    return {
        "task": "the user task restated",
        "task_type": "open | close | pick | place | retrieve | insert | pour | package | cut | press | other",
        "confidence": 0.0,
        "coordination": {
            "assignments": assignments,
            "secondary_required": True,
            "why_secondary": "one short sentence",
            "tooling": [{"tool": "tool id", "reason": "why this tool"}],
            "dependencies": [{"before": "what happens first", "then": "what it enables"}],
        },
        "feasibility": {
            "possible": True,
            "reason": "why the task can or cannot be done with what is visible",
            "missing": ["anything the task mentions that is not present"],
            "already_satisfied": False,
        },
        "scene": {
            "description": "one sentence",
            "objects": [
                {
                    "name": "short_snake_case_name",
                    "relevance": "target | obstruction | support | context",
                    "grounding_phrase": "two or three plain words a detector can find",
                    "state": "e.g. closed, open, sealed, unknown",
                }
            ],
            "target_object": "the object the task is really about",
            "obstruction": "the blocking object, or null",
            "accessibility": "accessible | blocked | out_of_reach | unknown",
        },
    }


def understanding_prompt(task: str, profile: EmbodimentProfile, width: int, height: int) -> str:
    holders = ", ".join(a.id for a in profile.holders()) or "none"
    manipulators = ", ".join(a.id for a in profile.manipulators()) or "none"
    return f"""You are the coordination brain of a multi-manipulator robot. You decide WHAT must
happen and WHO does it. This stage is understanding and role assignment only - no motion yet.

{profile.prompt_block()}

{profile.examples_block()}

USER TASK:
"{task}"

Decide, in this order:
1. Whether the task is possible with what is actually visible.
2. Which objects matter, and what state they are in.
3. Whether the object must be HELD or STEADIED while something is done to it. If yes, a
   holder ({holders}) holds it and a manipulator ({manipulators}) does the part work -
   never the same actor for both.
4. Which part is manipulated, and therefore which manipulator reaches it: a part on the
   left goes to the left-side arm, a part on the right to the right-side arm.
5. Which tool that arm needs, including whether a hooking profile would help hold an edge.
6. What must happen before what.

Be honest about non-involvement: if an arm is not needed, set involved to false and say why.
Be equally honest about feasibility: if the task names something not in the image, or the
scene is already in the requested state, say so instead of inventing objects.

For every object give a short 'grounding_phrase' - plain everyday words an open-vocabulary
detector can find ("cardboard box", "box flap", "blue bottle"). Avoid abstract words.

Count repeated parts and list EVERY instance separately with a spatial qualifier. An open box
normally has FOUR flaps, so list "left box flap", "right box flap", "front box flap" and
"back box flap" as four objects, not one. Look at the image and count what is there.
Aim for 4-8 objects covering the target, any obstruction, every part to be manipulated, and
the support surface.

{_coordinate_rules(width, height)}

{JSON_RULES}

RETURN EXACTLY THIS JSON STRUCTURE:
{json.dumps(understanding_schema(profile), indent=2)}
"""


# --------------------------------------------------------------------- actions

ACTION_FIELD_SPEC = """FIELD SPEC for each entry of "actions":
  step               integer from 1 upward, no gaps
  actor              one of the actor ids listed above - no others exist
  skill              a skill name from the ontology
  tool               a tool id from the manifest
  target             an object label, copied EXACTLY from the detected objects list
  contact_region     the exact part being touched, e.g. "left flap outer edge"
  interaction        e.g. press_and_hold, engage_and_pull, pinch, fold_inward
  description        one sentence a human can read
  motion_type        arc | fold | linear | press | grip | other
  contact_point      [x, y] - the ONE pixel where the tool first touches, on the target
  hinge_hint         [x, y] where the part pivots, or null when nothing rotates
  direction          short text, e.g. "inward over the opening"
  estimated_angle_deg  number, 0 when nothing rotates
  depends_on         list of step numbers that must finish first
  simultaneous_with  list of step numbers that run at the same time
  termination        the observable condition that ends this step

Then also return:
  final_state  {"description": ..., "verification": ...}
  risks        list of strings
  assumptions  list of strings
  confidence   number between 0 and 1"""

GEOMETRY_NOTE = """DO NOT emit trajectories, waypoints or point lists. A geometric solver builds
the exact path - approach, contact, manipulation, release, retract - from the segmentation masks,
using your motion_type, hinge_hint and contact_point. Giving it one accurate contact point is worth
far more than a list of guessed ones."""


def _detection_lines(detections: list[dict[str, Any]]) -> str:
    lines = []
    for det in detections:
        anchors = det.get("anchors") or {}
        anchor_text = ", ".join(f"{k}={[int(v) for v in val]}" for k, val in anchors.items())
        lines.append(
            f"- \"{det['label']}\": bbox={[int(v) for v in det['bbox']]}, "
            f"centroid={[int(c) for c in det['centroid']]}, area={int(det['area_px'])}px"
            + (f", anchors: {anchor_text}" if anchor_text else "")
        )
    return "\n".join(lines) or "(no detections - perception found nothing)"


def _repeated_parts(detections: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = {}
    for det in detections:
        key = (det.get("base_label") or det.get("label") or "").lower()
        groups.setdefault(key, []).append(det)

    blocks = [
        f"- {len(group)} instances of \"{label}\": "
        + "; ".join(f"\"{d['label']}\" at {[int(c) for c in d['centroid']]}" for d in group)
        for label, group in groups.items()
        if len(group) > 1
    ]
    if not blocks:
        return ""
    return (
        "\nREPEATED PARTS - every instance needs its own step:\n"
        + "\n".join(blocks)
        + "\n  Emit one step per instance, naming that exact instance label as its target.\n"
        "  Handle them SEQUENTIALLY (each depends_on the previous), inner or underlying parts\n"
        "  before the ones that overlap them.\n"
    )


def _committed_roles(
    understanding: dict[str, Any],
    profile: EmbodimentProfile,
    role_targets: dict[str, dict[str, Any]],
) -> str:
    assignments = ((understanding or {}).get("coordination") or {}).get("assignments") or {}
    lines = []
    for actor in profile.actors:
        block = assignments.get(actor.id) or {}
        if not block.get("involved"):
            lines.append(f"- {actor.id}: NOT involved - do not emit any step for it")
            continue
        region = block.get("contact_region")
        region = region if isinstance(region, str) else "unspecified"
        lines.append(
            f"- {actor.id}: role={block.get('role')}, tool={block.get('tool') or actor.default_tool}, "
            f"target={block.get('target')}, contact_region={region}"
        )
        det = role_targets.get(actor.id)
        if det:
            x0, y0, x1, y1 = (int(v) for v in det["bbox"])
            lines.append(
                f"    measured target \"{det['label']}\": bbox=[{x0},{y0},{x1},{y1}] "
                f"({x1 - x0}x{y1 - y0} px), centroid={[int(c) for c in det['centroid']]}"
            )
            lines.append(f"    -> its contact_point must lie inside [{x0},{y0},{x1},{y1}]")
        else:
            lines.append("    (no detection matched - place the contact point carefully)")
    return "\n".join(lines)


def _common_action_header(
    task: str,
    profile: EmbodimentProfile,
    understanding: dict[str, Any],
    detections: list[dict[str, Any]],
    role_targets: dict[str, dict[str, Any]],
) -> str:
    return f"""ACTORS (exactly these ids, no others): {', '.join(profile.actor_ids)}
SKILLS: {', '.join(sorted(profile.all_skills))}
TOOLS: {', '.join(sorted(profile.tools))}

USER TASK:
"{task}"

ROLES COMMITTED IN STAGE 1:
{_committed_roles(understanding, profile, role_targets)}
{_repeated_parts(detections)}
DETECTED OBJECTS - measured from this exact image, these pixels are ground truth:
{_detection_lines(detections)}"""


def action_prompt(
    task: str,
    profile: EmbodimentProfile,
    understanding: dict[str, Any],
    detections: list[dict[str, Any]],
    role_targets: dict[str, dict[str, Any]],
    width: int,
    height: int,
    insist: bool = False,
) -> str:
    """Autonomous mode: the model composes the step sequence itself."""
    nudge = (
        "\nYOUR PREVIOUS ANSWER RETURNED AN EMPTY ACTION LIST. That is invalid. Every task needs "
        "at least two concrete steps. Write them now.\n"
        if insist
        else ""
    )
    holders = ", ".join(a.id for a in profile.holders()) or "none"
    return f"""You are the coordination brain of a multi-manipulator robot. Stage 1 decided WHO
acts; now write the ordered action sequence.
{nudge}
{_common_action_header(task, profile, understanding, detections, role_targets)}

{GEOMETRY_NOTE}

HARD REQUIREMENTS
- "actions" must never be empty: 2 to 8 steps that actually complete the task.
- Every actor marked involved must appear; no actor marked not-involved may appear.
- A holder ({holders}) holds or carries whole objects; the other arms manipulate their parts.
  Never give a holder a step that folds, pries, cuts or opens a part it is also holding.
- contact_point must lie inside the target's bbox, near its centroid or an edge anchor.
  Never invent round numbers, never reuse an example's numbers.
- Repeated parts are handled one at a time, in a sensible order, with depends_on set.

{_coordinate_rules(width, height)}

{ACTION_FIELD_SPEC}

{JSON_RULES}

Return {{"actions": [...], "final_state": {{...}}, "risks": [...], "assumptions": [...],
"confidence": 0.0}} for THIS image and THIS task."""


def guided_prompt(
    task: str,
    profile: EmbodimentProfile,
    understanding: dict[str, Any],
    detections: list[dict[str, Any]],
    role_targets: dict[str, dict[str, Any]],
    steps: list[str],
    width: int,
    height: int,
    insist: bool = False,
) -> str:
    """Guided mode: the user supplied the breakdown; the model only binds it.

    Binding is strictly easier than composing, so this mode is both faster and far less
    likely to drift from what the operator asked for.
    """
    listing = "\n".join(f"  {index}. {text}" for index, text in enumerate(steps, start=1))
    return f"""You are the coordination brain of a multi-manipulator robot. The operator has
already written the procedure. You are NOT planning it - you are binding each of their steps to
this robot's actors, tools and the measured geometry.

{_common_action_header(task, profile, understanding, detections, role_targets)}

THE OPERATOR'S STEPS - bind these exactly:
{listing}

BINDING RULES - these override everything else
- Emit EXACTLY {len(steps)} actions, one per operator step, in the SAME order.
- Step N of your output must correspond to operator step N. Copy their wording into
  "description". Do not merge, split, reorder, add or drop steps.
- If a step needs an actor the profile does not have, choose the closest available actor and
  note the compromise in "description".
- If a step's target was not detected, still emit the step, set contact_point to your best
  estimate and lower confidence.
- depends_on defaults to the previous step number, since the operator wrote a sequence.

{GEOMETRY_NOTE}

{_coordinate_rules(width, height)}

{ACTION_FIELD_SPEC}

{JSON_RULES}

Return {{"actions": [...], "final_state": {{...}}, "risks": [...], "assumptions": [...],
"confidence": 0.0}}."""
