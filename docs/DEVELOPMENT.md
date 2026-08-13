# Development

## Layout

| Package | Responsibility |
| --- | --- |
| `core` | settings, logging, errors, geometry, artefact workspace, progress |
| `models` | the `ActionPlan` contract every stage agrees on |
| `embodiment` | profile schema and registry — the federation seam |
| `perception` | grounding, segmentation, part discovery, filters |
| `reasoning` | prompts, the VLM wrapper, JSON repair |
| `motion` | primitive synthesis |
| `rendering` | overlays and palette |
| `pipeline` | orchestration, grounding, validation, run registry |
| `adapters` | output formats |
| `api` | FastAPI app, routers, schemas, SSE |

Dependencies point inward: `api` → `pipeline` → {`perception`, `reasoning`, `motion`,
`rendering`, `adapters`} → `core` + `models`. Nothing in `core` imports a stage.

## Standards

* Python 3.10+, full type hints, `from __future__ import annotations`.
* Comments explain **why**, not what. Anything that looks arbitrary — a threshold, an
  ordering, a fallback — says what breaks without it.
* Shared helpers live in `core/geometry.py`. Never re-implement mask maths locally.
* No hardcoded paths. Everything comes from `get_settings()`.
* `ruff check` and `ruff format` (line length 100).

## Tests

```bash
make test        # pytest, no GPU and no model downloads
```

Tests cover settings resolution, geometry, profile validation, the artefact workspace,
JSON repair of truncated model output, and the API contract via `TestClient`. Anything
needing weights is out of scope for the suite — use `aihand plan` for that.

## Adding a stage

1. Put the logic in its own package with a service class and a docstring explaining the
   guarantee it provides.
2. Take a `ProgressReporter`; call `begin_stage`, then `result` / `metric` / `issue`.
3. Write artefacts through `RunWorkspace` so they land in the run directory and the
   manifest.
4. Wire it into `pipeline/orchestrator.py` between the existing stages.

## Debugging

```bash
AIHAND_LOG_LEVEL=DEBUG python main.py       # per-render, per-filter detail
AIHAND_LOG_JSON=true python main.py         # machine-readable lines
aihand doctor                               # driver, models, profile, output dir
aihand plan "close the box" --json          # one run, no browser
```

Every run leaves `outputs/runs/<date>/<id>/logs/run.jsonl` — the full event stream,
replayable after the fact.

## Traps worth knowing

* **Never hand Rich a string containing raw ANSI/OSC escapes.** Building an OSC-8
  hyperlink by hand and logging the result hangs the console for minutes. Use
  `core.logging.link_text`, which returns a Rich renderable.
* **Completion must not depend on one SSE message.** Poll `GET /plans/{id}`.
* **Keep all three segmenter proposals** during part discovery. The most confident mask
  for a point on a flap is usually the flap merged with the body.
* **Do not re-match a step that already matched a part instance.** It collapses every
  instance onto one mask.
