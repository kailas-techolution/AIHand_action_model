# Output format

Every run produces the same internal `ActionPlan`; an **adapter** decides how it is
serialised for the consumer. The adapter is named by the embodiment profile
(`output_adapter`), so a robot's downstream contract is part of its description.

## The plan

Each step carries three layers, in decreasing order of authority.

### 1. Primitive — the authoritative geometry

| Type | Fields |
| --- | --- |
| `arc` | `hinge` (two points), `angle_deg`, `sense`, `radius_px`, `axis_depth_hint` |
| `linear` | `start`, `end`, `length_px` |
| `press` | `at`, `direction` (unit vector), `depth_px` |
| `bilateral_grip` | `contacts` (two points), `close_by_px`, `grip_axis`, `surface` |

Motion planners want parameters, not polylines. Lula's `TaskSpacePathSpec` takes
`add_linear_path` / `add_three_point_arc`; cuRobo's `plan_grasp` takes a pose plus an
approach offset; RmpFlow follows target poses. Flattening an arc into points throws away
exactly what they need — the axis and the angle.

A grip is not a path, and encoding it as one produced a nonsensical line drawn across the
object. It is two contacts and a closing distance.

### 2. Envelope — what pixels cannot express

```json
{ "standoff_m": 0.10, "retract_m": 0.10, "approach_axis": "surface_normal",
  "phase_profile": { "approach": "fast_free", "contact": "guarded_slow",
                     "manipulation": "medium", "retract": "fast_free" },
  "tool_state": { "approach": "open", "contact": "closing", "manipulation": "engaged" } }
```

**No timestamps or velocities are emitted, by design.** Lula and cuRobo retime
trajectories themselves; invented timings would be discarded or, worse, obeyed. Speed
intent travels as a per-phase class instead.

### 3. Trajectory — derived polyline

`approach` · `contact` · `manipulation` · `release` · `retract`, plus `height_classes`
(`on_surface` / `above_surface` / `free_space`) so the depth stage knows how to lift each
phase. `derived_from` records that it came from the primitive.

### Grounding and safety

Each step reports the detection it was tied to, the match score, and whether a contact was
snapped onto the mask. `safety.executable_in_3d` is **always false**: these are
image-plane coordinates until depth and camera-to-robot calibration resolve them.

## `generic` adapter

`{"status": "success", "data": {run_id, task, mode, embodiment, plan, detections, timings}}` —
the whole plan, nothing robot-specific.

## `aihand` adapter

Matches AIHand's `RecipeModel`
(`AIHand-backend/Database/v2/models/recipe_models.py`) inside the house envelope, so a
plan can be handed straight to the existing consumer.

```json
{ "status": "success",
  "data": {
    "recipe": {
      "action_string": "close the box",
      "title": "Close the box",
      "overall_feasibility": true,
      "execution_summary": { "total_steps": 3, "executable_steps": 3,
                             "source": "cognitive_action_model",
                             "total_groups": 2, "processing_time_sec": 46.2 },
      "group_titles": { "1": "Hold the box", "2": "Fold the flaps" },
      "group_constraints": [ { "group_number": 2, "prerequisites": ["cardboard box"] } ],
      "steps": [ { "step_number": 1, "text": "…", "action_type": "hold",
                   "target_object": "cardboard box", "group_number": 1,
                   "sequence_in_group": 1, "required_objects": ["cardboard box"],
                   "model_available": true, "can_execute": true, "skill_ref_id": null } ],
      "total_missing_objects": [], "available_objects_detected": ["cardboard box", "flap (left)"]
    },
    "cognitive_action_model": { "…": "primitives, trajectories, envelopes, grounding, safety" }
  } }
```

Mapping notes:

* `action_type` is the skill reduced to a verb: `SECONDARY_FOLD_FLAP` → `fold`.
* **Grouping**: a new group opens whenever a step depends on one already in the current
  group — that dependency is exactly where parallel work must stop.
* `skill_ref_id` is always `null`. It points into AIHand's learned-skill collection, whose
  ids this service does not know; the executor resolves them. A guess would be worse than
  nothing.
* The CAM-native detail travels under `cognitive_action_model`, so nothing is lost for
  consumers that want the geometry.

## Writing an adapter

```python
from cognitive_action_model.adapters.base import OutputAdapter, register

class MyRobotAdapter(OutputAdapter):
    name = "myrobot"
    def format(self, plan, context):
        return {"steps": [s.model_dump(mode="json") for s in plan.steps]}

register(MyRobotAdapter())
```

Then set `output_adapter: myrobot` in that robot's profile.
