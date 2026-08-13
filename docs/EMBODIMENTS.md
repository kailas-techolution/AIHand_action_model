# Embodiments

The robot is data. `AIHand_action_model` contains no reference to any specific machine —
it reads a profile from `profiles/<name>.yaml` and plans for whatever that describes.
Select one with `AIHAND_EMBODIMENT=<name>`.

```bash
aihand profiles list
aihand profiles show aihand
```

## Why this is the important seam

Three things vary between robots and nothing else does: which mechanisms exist and what
each is *for*, which tools they carry, and the doctrine governing how they cooperate.
All three live in the profile, and all three are injected into every prompt, so changing
robot changes the plan without changing a line of Python.

## Schema

### Top level

| Field | Required | Meaning |
| --- | --- | --- |
| `name` | ✓ | identifier; must match the filename |
| `display_name` | ✓ | human-readable name |
| `description` | | one paragraph, shown to the model |
| `version` | | profile version |
| `actors` | ✓ | the independently controllable mechanisms |
| `tools` | | end-effectors, keyed by id |
| `skills` | | ontology, grouped (`primary`, `secondary`, `coordination`, …) |
| `doctrine` | | coordination rules injected into every prompt |
| `examples` | | worked references, `{task, narrative}` |
| `part_words` | | nouns denoting a manipulable part (`flap`, `lid`, `cap`, …) |
| `holding_skill_words` | | verbs that mean "is holding", used by motion synthesis |
| `output_adapter` | | which adapter formats the result (`generic`, `aihand`) |
| `coordinate_frame` | | defaults to `image_pixels_2d` |

### `actors[]`

| Field | Meaning |
| --- | --- |
| `id` | referenced by every step |
| `display`, `kind` | description shown to the model |
| `role_class` | **`holder`** carries whole objects · **`manipulator`** works on parts |
| `side` | `left` \| `right` \| `centre` — drives reach matching |
| `capabilities` | verbs the model may reason about |
| `default_tool`, `tools` | tool ids this actor can carry |
| `joints` | authoritative URDF joint names, for the executor |
| `policy` | a sentence of guidance about when to prefer this actor |

`role_class` is the load-bearing field. It is what makes "the holder holds, the
manipulator manipulates" enforceable without knowing any robot's actor names, and it
drives the two-sided grip, the doctrine warnings and the overlay colours.

### `tools{}`

| Field | Meaning |
| --- | --- |
| `id`, `display`, `arm` | identity and owning actor |
| `capabilities`, `skills` | what it can do |
| `use_when` / `avoid_when` | how the model chooses between tools — write these carefully |
| `joints`, `links` | authoritative URDF names |
| `coupled` | several physical parts acting as one logical tool |
| `hooking` | can catch or hook an edge for support |
| `notes` | e.g. a naming discrepancy between the brief and the URDF |

`use_when` / `avoid_when` do most of the work in tool selection. Vague entries produce
vague choices.

## Adding a robot

1. Copy `profiles/aihand.yaml` to `profiles/myrobot.yaml`.
2. Replace the actors. Mark exactly the mechanisms that carry whole objects as `holder`.
3. List the tools with their real URDF joints. Fill in `use_when` / `avoid_when`.
4. Write the doctrine — the rules a good operator would state out loud.
5. Add one or two worked `examples`.
6. Pick an `output_adapter` (`generic`, or write one — see
   [OUTPUT_FORMAT.md](OUTPUT_FORMAT.md)).
7. `AIHAND_EMBODIMENT=myrobot python main.py`, then `aihand profiles show myrobot`.

Validation is strict and runs at load: a tool naming an unknown actor, or an actor
naming an unknown tool, fails immediately with the offending name.

## Per-request override

`POST /api/v1/plans` accepts `"embodiment": "myrobot"`, so one service can plan for
several machines.
