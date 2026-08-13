# Cognitive Action Model — Architecture

**Cognitive Action Model (CAM)** turns a natural-language task plus a scene image into a
grounded, executable **action plan** for a multi-manipulator robot.

It is embodiment-agnostic. The robot it plans for is supplied as a **profile** — AIHand is
the first one. Nothing outside `profiles/` and `adapters/` knows what AIHand is.

```
                    task (+ optional user steps)  +  image (upload | URL | path)
                                    │
   ┌────────────────────────────────┼────────────────────────────────┐
   │                         reasoning.scene                         │  WHAT / WHO / WHY
   │        VLM: objects, feasibility, actor roles, tool choice      │
   └────────────────────────────────┬────────────────────────────────┘
                                    │ object phrases
   ┌────────────────────────────────┼────────────────────────────────┐
   │                          perception                             │  WHERE exactly
   │   grounding (DINO) → segmentation (SAM2) → parts → geometry     │
   └────────────────────────────────┬────────────────────────────────┘
                                    │ masks, anchors, instances
   ┌────────────────────────────────┼────────────────────────────────┐
   │                        reasoning.actions                        │  ORDER / DEPENDENCY
   │      VLM: compact semantic steps (no coordinates emitted)       │
   └────────────────────────────────┬────────────────────────────────┘
                                    │ semantic steps
   ┌────────────────────────────────┼────────────────────────────────┐
   │                            motion                               │  HOW it moves
   │  geometric synthesis: folds, grips, translations, standoffs     │
   └────────────────────────────────┬────────────────────────────────┘
                                    │
             validation → safety → rendering → adapters.aihand → artefacts
```

## Why the VLM does not emit coordinates

A 4B VLM names the right motion but writes badly scaled coordinate sequences (five-pixel
paths on a thousand-pixel box). The **semantics come from the model, the geometry comes from
the masks**. This is also the single biggest speed win: the action pass shrinks from ~6000
generated characters to ~2000, cutting it from 30–81 s to ~14 s.

## Package layout

```
cognitive_action_model/
  core/          config (env + yaml), logging, errors, artefact workspace, shared geometry
  embodiment/    profile schema, registry, loader   ← the federation seam
  perception/    grounding, segmentation, parts, geometry, service
  reasoning/     prompts, planner, parsing, service
  motion/        synthesis, validation
  rendering/     overlays, palette
  pipeline/      stages, orchestrator, run registry
  adapters/      output formatters (aihand, generic)
  api/           FastAPI app, versioned routers, schemas, SSE
  cli.py
profiles/        aihand.yaml  ← the robot, as data
config/          default.yaml
```

## The federation seam

`EmbodimentProfile` is loaded from YAML. It carries actors, tools (with URDF joints),
the skill ontology, coordination doctrine and reference examples. Selecting a different
robot is `CAM_EMBODIMENT=<name>` — no code change.

A profile MUST provide:

| field | meaning |
| --- | --- |
| `name`, `display_name`, `description` | identity |
| `actors[]` | id, display, kind, capabilities, default_tool, joints |
| `tools{}` | id, display, arm, capabilities, skills, use_when, avoid_when, joints |
| `skills{}` | ontology grouped by actor class |
| `doctrine[]` | coordination rules injected into every prompt |
| `examples[]` | worked reference examples |
| `output_adapter` | which adapter formats the final plan |

## Public contracts (stable)

```python
PerceptionService.locate(image, phrases, expected_parts=None) -> Scene
ReasoningService.understand(image, task, profile)             -> SceneUnderstanding
ReasoningService.compose(image, task, understanding, scene, steps=None) -> list[SemanticStep]
MotionSynthesiser.build(step, target, context)                -> Trajectory
PlanValidator.check(plan, scene, profile)                     -> SafetyReport
OutputAdapter.format(plan)                                    -> dict
```

Every stage is pure with respect to its inputs and reports progress through a
`ProgressReporter`, so the API can stream it and the CLI can print it.

## Execution modes

| mode | input | passes | typical time |
| --- | --- | --- | --- |
| `autonomous` | task only | understand → perceive → compose | ~40 s warm |
| `guided` | task + user steps | understand → perceive → bind steps | ~25 s warm |

In `guided` mode the user's breakdown replaces step invention; the model only binds each
step to an actor, tool and target, so it cannot drift from the requested procedure.

## Artefact workspace

Everything a run produces is written under `CAM_OUTPUT_DIR` (default `./outputs`):

```
outputs/runs/<YYYY-MM-DD>/<run_id>/
  input/source.png
  perception/detections.png masks.png parts.png perception.json
  plan/trajectory.png composite.png plan.json
  export/aihand_actions.json
  logs/run.jsonl
  run.json            ← manifest: request, timings, artefact index
```

## Logging

`core.logging` wraps **rich**. Every line is categorised and coloured, and RESULT lines
carry OSC-8 hyperlinks so artefact paths are clickable in the terminal:

`STAGE` cyan · `RESULT` green + link · `METRIC` dim · `ISSUE` yellow · `WARNING` yellow ·
`ERROR` red · `DEBUG` dim grey

## API

All functionality is exposed over HTTP; the HTML page is only a test client.

```
GET  /api/v1/health                 service, device, model and profile status
GET  /api/v1/embodiments            available profiles
GET  /api/v1/embodiments/{name}     actors, tools, skills, doctrine
POST /api/v1/plans                  create a run (multipart or JSON with image_url)
GET  /api/v1/plans/{id}             result (202 while running)
GET  /api/v1/plans/{id}/events      SSE progress stream
GET  /api/v1/plans/{id}/artifacts   artefact index
GET  /api/v1/plans                  recent runs
POST /api/v1/models/warmup          preload models
```

Completion is detectable by **polling `/plans/{id}` alone**; SSE is progress only. This is
deliberate — a UI that depends on one streamed message hangs when a tab is backgrounded.
