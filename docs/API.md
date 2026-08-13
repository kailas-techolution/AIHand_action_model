# API

Base URL: `/api/v1`. Interactive reference at `/docs`, machine-readable schema at
`/api/v1/openapi.json`.

Every response error carries a stable `code`, so clients branch on that rather than on
message text.

## Service

### `GET /health`
Device, GPU memory, model load state and the active embodiment.

```json
{ "status": "ok", "service": "Cognitive Action Model", "version": "1.0.0",
  "embodiment": "aihand", "device": "cuda",
  "gpu": { "name": "...", "total_gb": 8.2, "free_gb": 7.7, "used_gb": 0.5 },
  "models": { "reasoning": { "model": "...", "quantization": "4bit", "loaded": true },
              "perception": { "loaded": true }, "ready": true },
  "output_dir": "/…/outputs", "warmup": { "running": false, "error": null } }
```

## Embodiments

### `GET /embodiments`
Every profile the service can see, with validity.

### `GET /embodiments/{name}`
Actors, tools (with their URDF joints), the skill ontology, doctrine and output adapter.

## Plans

### `POST /plans` → `202`

Accepts **multipart/form-data** or **application/json**.

| Field | Type | Notes |
| --- | --- | --- |
| `task` | string, required | what the robot should achieve |
| `image` | file | multipart only |
| `image_url` | string | fetched server-side; must return `image/*` |
| `image_path` | string | server-local file, for CLI and tests |
| `steps` | string[] | operator breakdown — supplying it selects guided mode |
| `mode` | `autonomous` \| `guided` | inferred from `steps` when omitted |
| `embodiment` | string | overrides the configured profile for this run |

Image resolution order: **upload → `image_url` → `image_path` → configured sample.**

```json
{ "run_id": "9fab0b760cb3", "status": "queued", "mode": "autonomous",
  "links": { "self": "/api/v1/plans/9fab0b760cb3",
             "events": "/api/v1/plans/9fab0b760cb3/events",
             "artifacts": "/api/v1/plans/9fab0b760cb3/artifacts" } }
```

### `GET /plans/{run_id}`

**The authoritative completion signal.** `202` while running, `200` with the full result
when done, `500` with an error `code` when it failed.

```json
{ "run_id": "…", "status": "done", "request": {…}, "plan": {…}, "export": {…},
  "export_format": "aihand", "images": { "composite": "/artifacts/…/composite.png" },
  "artifacts": [ { "name": "plan", "section": "plan", "url": "…", "bytes": 12043 } ],
  "model_output": { "understanding": "…", "actions": "…" },
  "timings": { "understanding": {…}, "perception": {…}, "composition": {…}, "total_seconds": 46.2 } }
```

### `GET /plans/{run_id}/events`

`text/event-stream`. Progress only. Each event:

```json
{ "seq": 12, "t": 8.31, "category": "RESULT", "stage": "perceive", "message": "7 object(s) localised" }
```

Categories mirror the terminal logger: `STAGE` `RESULT` `METRIC` `ISSUE` `WARNING`
`ERROR` `DEBUG`, plus a terminal `final`. Comment lines (`: keepalive`) arrive when idle.

> Never treat the stream as the only completion signal. Poll `GET /plans/{id}` alongside
> it — a backgrounded browser tab can miss the final message entirely.

### `GET /plans` · `GET /plans/{run_id}/artifacts`
Recent runs (memory first, then manifests on disk); and the artefact index for one run.

## Models

`POST /models/warmup` starts a background preload; `GET /models/warmup` reports progress.
Worth calling at startup — it removes 12–28 s from the first request.

## Error codes

| code | HTTP | meaning |
| --- | --- | --- |
| `invalid_request` | 400 | the request is unusable (missing task, bad body) |
| `image_source_error` | 400 | no image, or it could not be fetched or decoded |
| `run_not_found` | 404 | unknown run id |
| `profile_not_found` | 404 | no such embodiment profile |
| `validation_error` | 422 | body did not match the schema |
| `model_unavailable` | 503 | weights could not be loaded (no VRAM, no network) |
| `reasoning_failed` | 502 | the model returned nothing usable |
| `perception_failed` | 502 | detection or segmentation failed |
| `internal_error` | 500 | unexpected |
