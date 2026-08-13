# AIHand Action Model

Turns a natural-language task and a scene image into a **grounded action plan** for a
multi-manipulator robot: what happens, which mechanism does it, with which tool, in what
order, and exactly where on the object each contact lands.

The robot is described by a **profile**, not by the code. AIHand ships as
`profiles/aihand.yaml`; adding another machine is a YAML file, not a refactor.

```text
        task (+ optional operator steps)  +  image (upload | URL | path)
                                │
   understand   VLM  ─────────► objects, feasibility, actor roles, tool choice
                                │  object phrases
   perceive     DINO + SAM2 ──► boxes, masks, part instances, contact anchors
                                │  measured geometry
   compose      VLM  ─────────► ordered semantic actions (no coordinates)
                                │
   ground       ─────────────► contacts snapped to masks, implausible matches refused
   synthesise   ─────────────► motion primitives: arc / linear / press / bilateral grip
   render + export ──────────► overlays, plan.json, robot-specific payload
```

## Why the model does not emit coordinates

A 4B vision-language model names the right motion but writes badly scaled coordinate
sequences — five-pixel paths on a thousand-pixel box. So **semantics come from the model,
geometry comes from the masks**.

Measured over 34 real runs, per-phase coordinate arrays were 48% of all generated tokens
and every one of them was discarded by motion synthesis. Removing them cut the action pass
from 30–81 s to ~14 s and made the trajectories *more* accurate, not less.

## Quickstart

```bash
cp .env.example .env          # then edit if you need a HF token or a shared model cache
make install                  # or: pip install -e .
python main.py                # http://127.0.0.1:7860   (UI)  ·  /docs  (OpenAPI)
```

Torch is intentionally not a hard dependency — the CUDA build must match your driver:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[gpu]"       # adds bitsandbytes for 4-bit loading
make doctor                   # verifies driver, models, profile, output dir
```

## Two modes

| Mode | You provide | The model does | Typical |
| --- | --- | --- | --- |
| **Autonomous** | the task | decides the whole sequence | ~45 s warm |
| **Guided** | the task **and** your steps | binds each of your steps to an actor, tool and target | ~30 s warm |

Guided mode never reorders, merges, drops or invents steps — it emits exactly one action
per step you wrote, so the procedure stays yours.

```bash
aihand plan "close the box" --image scene.jpg
aihand plan "close the box" --step "hold the box steady" --step "fold the left flap"
```

## API

Everything is reachable over HTTP; the page at `/` is only a test client.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | device, GPU memory, model state, active profile |
| `GET` | `/api/v1/embodiments` | robots this service can plan for |
| `GET` | `/api/v1/embodiments/{name}` | actors, tools, skills, doctrine |
| `POST` | `/api/v1/plans` | create a run (multipart **or** JSON with `image_url`) |
| `GET` | `/api/v1/plans` | recent runs |
| `GET` | `/api/v1/plans/{id}` | result — `202` while running |
| `GET` | `/api/v1/plans/{id}/events` | SSE progress stream |
| `GET` | `/api/v1/plans/{id}/artifacts` | files the run produced |
| `POST` | `/api/v1/models/warmup` | preload weights |

```bash
curl -H 'Content-Type: application/json' \
     -d '{"task":"close the box","image_url":"https://example.com/scene.jpg"}' \
     http://127.0.0.1:7860/api/v1/plans
```

`GET /plans/{id}` is the **authoritative** completion signal. The event stream carries
progress only — a client that waits solely on a streamed "finished" message will hang the
moment a browser deprioritises its tab.

## Where results go

```text
outputs/runs/<YYYY-MM-DD>/<run_id>/
  input/source.png
  perception/detections.png  masks.png  perception.json
  plan/trajectory.png  composite.png  plan.json
  export/aihand.json
  logs/run.jsonl
  run.json            ← manifest: request, timings, artefact index
```

Terminal output is categorised — `STAGE` `RESULT` `METRIC` `ISSUE` `WARNING` `ERROR`
`DEBUG` — and `RESULT` lines carry clickable links to the file just written. Set
`AIHAND_LOG_JSON=true` for one JSON object per line instead.

## Trajectories

Each step carries three layers, in decreasing order of authority:

1. **primitive** — the parameterised motion, and the authoritative geometry:
   `arc` (hinge line, angle, sense, radius), `linear`, `press`, `bilateral_grip`.
2. **envelope** — metric `standoff_m`, `approach_axis`, per-phase `tool_state` and speed class.
3. **trajectory** — a polyline *derived* from the primitive, for rendering and for
   consumers that only take waypoints.

No timestamps or velocities are emitted, deliberately: Lula and cuRobo retime trajectories
themselves, and RmpFlow follows target poses. A flap fold is modelled as a projected swing
about its crease, because the crease lies *in* the image plane — rotating the tip by the
full angle on screen throws the path off the image.

3D execution is always reported as blocked: these are image-plane coordinates until depth
(RGB-D or 6D pose) and camera-to-robot calibration resolve them.

## Adding a robot

Drop `profiles/<name>.yaml` in and set `AIHAND_EMBODIMENT=<name>`. The profile declares
actors (each `holder` or `manipulator`), tools with their real URDF joints, the skill
ontology, the coordination doctrine injected into every prompt, and which output adapter
formats the result. See [docs/EMBODIMENTS.md](docs/EMBODIMENTS.md).

## Documentation

| | |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | design and the stage contracts |
| [docs/API.md](docs/API.md) | endpoints, payloads, error codes |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | every setting and its effect |
| [docs/EMBODIMENTS.md](docs/EMBODIMENTS.md) | the profile schema, adding a robot |
| [docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md) | generic and AIHand payloads |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | layout, tests, adding a stage |

## Layout

```text
AIHand_action_model/
  core/         settings, logging, errors, geometry, artefact workspace, progress
  models/       the ActionPlan contract
  embodiment/   profile schema and registry      ← the federation seam
  perception/   grounding, segmentation, part discovery, filters
  reasoning/    prompts, planner, JSON repair
  motion/       primitive synthesis
  rendering/    overlays and palette
  pipeline/     orchestration, grounding, validation, run registry
  adapters/     output formats (generic, aihand)
  api/          FastAPI app, routers, schemas, SSE
  cli.py
profiles/       robots, as data
config/         non-secret defaults
```
