# Configuration

Precedence, highest first:

1. environment variables (`AIHAND_*`)
2. `.env` in the project root
3. `config/default.yaml`
4. the defaults in `AIHand_action_model/core/settings.py`

Nested settings use a double underscore: `AIHAND_REASONING__DEVICE=cuda` sets
`reasoning.device`. No path is hardcoded — everything derives from the package location
and can be overridden.

```bash
aihand config     # print the effective settings, secrets masked
```

## Top level

| Setting | Env | Default | Effect |
| --- | --- | --- | --- |
| `embodiment` | `AIHAND_EMBODIMENT` | `aihand` | which profile to plan for |
| `output_dir` | `AIHAND_OUTPUT_DIR` | `./outputs` | where run artefacts are written |
| `profiles_dir` | `AIHAND_PROFILES_DIR` | `./profiles` | where profiles are discovered |
| `model_cache_dir` | `AIHAND_MODEL_CACHE_DIR` | unset | sets `HF_HOME`; share weights between projects |
| `sample_image` | `AIHAND_SAMPLE_IMAGE` | unset | used when a request supplies no image |
| `hf_token` | `HF_TOKEN` | unset | only needed for gated checkpoints |
| `max_image_side` | `AIHAND_MAX_IMAGE_SIDE` | `1280` | images downscaled before inference; lower is faster and coarser |
| `keep_runs` | `AIHAND_KEEP_RUNS` | `50` | runs held in memory; disk is the durable record |
| `log_level` | `AIHAND_LOG_LEVEL` | `INFO` | `DEBUG` shows per-render and per-filter detail |
| `log_json` | `AIHAND_LOG_JSON` | `false` | one JSON object per line, for shipping |
| `log_hyperlinks` | `AIHAND_LOG_HYPERLINKS` | `true` | clickable artefact links |

## `reasoning`

| Setting | Default | Effect |
| --- | --- | --- |
| `model_id` | `Qwen/Qwen3-VL-4B-Instruct` | the vision-language model |
| `device` | `auto` | `auto` uses CUDA when present |
| `quantization` | `auto` | `auto` loads 4-bit below `quantize_below_vram_gb` |
| `quantize_below_vram_gb` | `12` | an 8 GB card quantises; a 24 GB card does not |
| `max_new_tokens_understanding` | `700` | raising this costs ~42 ms per token |
| `max_new_tokens_actions` | `900` | the action pass emits semantics only, so it stays small |

An output token costs roughly **95×** a prompt token. Trimming prompts barely helps;
trimming what the model *writes* is what makes runs fast.

## `perception`

| Setting | Default | Effect |
| --- | --- | --- |
| `box_threshold` / `text_threshold` | `0.18` / `0.20` | low on purpose — recall matters, the filters clean up |
| `max_per_phrase` | `6` | instances kept per queried phrase |
| `duplicate_iou` | `0.85` | above this, two detections are the same region |
| `speck_ratio` | `0.2` | drops instances far smaller than their phrase's largest |
| `part_grid` | `14` | prompt-point density for geometric part discovery |
| `part_min/max_area_ratio` | `0.03` / `0.45` | what counts as "a part of" the parent |
| `part_overlap_iou` | `0.25` | how distinct discovered parts must be |

## `motion`

| Setting | Default | Effect |
| --- | --- | --- |
| `waypoints` | `9` | floor; density is arc-length based per motion |
| `approach_standoff` / `retract_standoff` | `1.0` / `0.9` | × reference scale, in pixels |
| `fold_lift` | `0.28` | how far a folding part lifts, as a fraction of its length |
| `fold_foreshorten` | `0.75` | projected length of a folded part |
| `grip_squeeze_ratio` | `0.05` | how far opposing jaws close, as a fraction of width |

## `server`

| Setting | Default | Effect |
| --- | --- | --- |
| `host` / `port` | `0.0.0.0` / `7860` | bind address |
| `cors_origins` | `["*"]` | tighten before exposing the service |
| `max_upload_mb` | `32` | also caps `image_url` downloads |
| `warmup_on_start` | `false` | `true` trades startup time for a fast first request |
| `sse_keepalive_s` | `15` | idle comment interval on the event stream |
