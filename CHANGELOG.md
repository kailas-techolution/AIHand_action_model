# Changelog

## 1.0.0

First release as **Cognitive Action Model**, restructured from the Flask prototype.

### Added
* Reusable `cognitive_action_model` package with classified modules and shared helpers.
* **Embodiment profiles** — the robot is data (`profiles/aihand.yaml`); planning code
  names no specific machine. Per-request override via `embodiment`.
* **FastAPI** service under `/api/v1` with typed schemas, generated OpenAPI, uniform
  error codes and SSE progress. The HTML page is now only a test client.
* **Guided mode**: supply your own breakdown and the model binds each step to an actor,
  tool and target without reordering or inventing.
* Image input by **upload, URL or path**.
* **Motion primitives** — `arc`, `linear`, `press`, `bilateral_grip` — as the
  authoritative geometry, with metric standoff, approach axis, tool state and per-phase
  speed class. Polylines are derived artefacts.
* **Output adapters**; `aihand` emits AIHand's `RecipeModel` shape.
* Organised artefact workspace `outputs/runs/<date>/<id>/` with a manifest.
* Categorised colour logging with clickable artefact links; `CAM_LOG_JSON` for shipping.
* `cam` CLI: `plan`, `serve`, `profiles`, `config`, `doctor`.
* Packaging, `.env.example`, `config/default.yaml`, Makefile, tests, docs.

### Changed
* The action pass no longer emits coordinates — measured at 48% of generated tokens and
  entirely discarded. Action pass **30–81 s → ~14 s**.
* SAM2 image embeddings are computed once per image and reused, halving part search with
  bit-identical masks.
* Perception weights load in parallel with the first model pass.
* Waypoint density is arc-length based instead of a fixed count.

### Fixed
* The understanding pass truncated at its token cap in 19 of 34 runs, silently dropping an
  actor's assignment. Coordination is now serialised first and the schema is slimmer.
* A committed Hugging Face token was removed from configuration. **Rotate that token.**

### Security
* Secrets are read from the environment; `.env` is gitignored and `.env.example` documents
  every variable.
