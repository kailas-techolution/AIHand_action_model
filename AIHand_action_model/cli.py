"""Command line interface.

    aihand plan "close the box" --image scene.jpg
    aihand plan "close the box" --step "hold the box" --step "fold the left flap"
    aihand serve --port 7860
    aihand profiles list
    aihand config
    aihand doctor

Planning runs in-process, so the CLI is also the quickest way to check a change without
a browser. Exits non-zero when the resulting plan has safety blockers, which makes it
usable in a pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .core.logging import Category, configure_logging, get_logger, link_text
from .core.settings import get_settings
from .version import __version__


def _plan(args: argparse.Namespace) -> int:
    from .pipeline import PlanningPipeline, PlanRequest, RunRegistry

    settings = get_settings()
    log = get_logger("cli")

    image = args.image or (str(settings.sample_image) if settings.sample_image else None)
    if args.image_url:
        import httpx

        target = settings.output_dir / "cli-download.png"
        target.write_bytes(httpx.get(args.image_url, timeout=settings.request_timeout_s).content)
        image = str(target)
    if not image or not Path(image).exists():
        log.error("no image: pass --image, --image-url, or set AIHAND_SAMPLE_IMAGE")
        return 2

    registry = RunRegistry(settings)
    pipeline = PlanningPipeline(settings)
    record = registry.create(
        PlanRequest(task=args.task, image_path=image, steps=list(args.step or []))
    )
    try:
        result = pipeline.run(record)
        record.complete(result)
    except Exception as exc:
        log.error(f"planning failed: {exc}")
        return 1

    if args.json:
        print(json.dumps(result["plan"], indent=2))
        return 0

    plan = result["plan"]
    log.result(f"{plan['task']} — {len(plan['steps'])} step(s) in {result['timings']['total_seconds']}s")
    for step in plan["steps"]:
        primitive = (step.get("primitive") or {}).get("type", "—")
        grounded = step["grounding"]["status"]
        log.emit(
            Category.RESULT,
            f"  {step['step']}. [{step['actor']}] {step['skill']} -> {step['target']} "
            f"({primitive}, {step['motion']['waypoints']} waypoints, {grounded})",
        )
    for blocker in plan["safety"]["blockers"]:
        log.error(f"  blocker: {blocker}")
    for warning in plan["safety"]["warnings"]:
        log.issue(f"  {warning}")
    for name, path in result["images"].items():
        log.emit(Category.RESULT, f"  {name}", artifact=record.workspace.artifacts[name].path)

    return 1 if plan["safety"]["blockers"] else 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "AIHand_action_model.api.app:create_app",
        factory=True,
        host=args.host or settings.server.host,
        port=args.port or settings.server.port,
        reload=args.reload,
    )
    return 0


def _profiles(args: argparse.Namespace) -> int:
    from .embodiment import get_profile, list_profiles

    if args.action == "show":
        print(json.dumps(get_profile(args.name).summary(), indent=2))
        return 0
    log = get_logger("cli")
    for entry in list_profiles():
        mark = "*" if entry.get("is_default") else " "
        log.result(
            f"{mark} {entry['name']:<12} {entry.get('display_name', '')} — "
            f"{len(entry.get('actors', []))} actors, {len(entry.get('tools', []))} tools"
        )
    return 0


def _config(args: argparse.Namespace) -> int:
    settings = get_settings()
    payload: dict[str, Any] = json.loads(settings.model_dump_json())
    if payload.get("hf_token"):
        payload["hf_token"] = "***"  # never print a secret
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _doctor(args: argparse.Namespace) -> int:
    """Check everything a run depends on, and say plainly what is missing."""
    log = get_logger("doctor")
    settings = get_settings()
    problems = 0

    try:
        import torch

        log.result(f"torch {torch.__version__} (CUDA build {torch.version.cuda})")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            log.result(
                f"GPU {torch.cuda.get_device_name(0)} — {total / 1e9:.1f} GB "
                f"({free / 1e9:.1f} GB free)"
            )
        else:
            log.issue("CUDA unavailable — planning will run on CPU and take minutes per request")
            problems += 1
    except Exception as exc:
        log.error(f"torch missing or broken: {exc}")
        problems += 1

    for module in ("transformers", "fastapi", "pydantic", "cv2", "PIL", "rich"):
        try:
            __import__(module)
            log.metric(f"{module} present")
        except Exception:
            log.error(f"{module} MISSING")
            problems += 1

    try:
        from .embodiment import get_profile

        profile = get_profile()
        log.result(
            f"profile '{profile.name}' valid — {len(profile.actors)} actors, "
            f"{len(profile.tools)} tools, adapter '{profile.output_adapter}'"
        )
    except Exception as exc:
        log.error(f"embodiment profile invalid: {exc}")
        problems += 1

    try:
        probe = settings.output_dir / ".write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        log.result("output directory writable", artifact=settings.output_dir)
    except Exception as exc:
        log.error(f"output directory not writable: {exc}")
        problems += 1

    if settings.hf_token:
        log.metric("Hugging Face token present")
    else:
        log.metric("no Hugging Face token (only needed for gated checkpoints)")

    if problems:
        log.issue(f"{problems} problem(s) found")
    else:
        log.result("environment looks healthy")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aihand", description=f"AIHand Action Model {__version__}")
    parser.add_argument("--log-level", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="plan a task and write artefacts")
    plan.add_argument("task")
    plan.add_argument("--image", help="path to a scene image")
    plan.add_argument("--image-url", help="download the scene image")
    plan.add_argument("--step", action="append", help="operator step (repeatable) — enables guided mode")
    plan.add_argument("--json", action="store_true", help="print the plan as JSON")
    plan.set_defaults(func=_plan)

    serve = sub.add_parser("serve", help="run the HTTP service")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=_serve)

    profiles = sub.add_parser("profiles", help="inspect embodiment profiles")
    profiles.add_argument("action", choices=["list", "show"], nargs="?", default="list")
    profiles.add_argument("name", nargs="?")
    profiles.set_defaults(func=_profiles)

    config = sub.add_parser("config", help="print effective settings")
    config.set_defaults(func=_config)

    doctor = sub.add_parser("doctor", help="check the environment")
    doctor.set_defaults(func=_doctor)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(level=args.log_level)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
