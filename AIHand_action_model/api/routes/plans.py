"""Planning runs.

A run is accepted immediately and executed on a worker thread, so the caller gets an id
in milliseconds rather than holding a connection open for a minute.

The image may arrive three ways - an uploaded file, a URL to fetch, or a server-local
path - because the same service is driven from a browser, from another service, and from
the command line.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError as PydanticValidationError
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ...core.errors import ImageSourceError, InvalidRequestError, RunNotFoundError
from ...core.logging import get_logger
from ...core.settings import Settings
from ...core.workspace import RunWorkspace, recent_runs
from ...pipeline.orchestrator import PlanningPipeline
from ...pipeline.runs import PlanRequest, RunRecord, RunRegistry
from ...embodiment.registry import get_profile
from ..deps import get_pipeline, get_registry, get_settings
from ..schemas import PlanCreateRequest, PlanCreatedResponse
from ..sse import event_stream

router = APIRouter()
log = get_logger("api.plans")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# --------------------------------------------------------------- image input


def _fetch_image(url: str, destination: Path, settings: Settings) -> Path:
    """Download a scene image, refusing anything that is not one."""
    limit = settings.server.max_upload_mb * 1024 * 1024
    try:
        with httpx.stream(
            "GET", url, timeout=settings.request_timeout_s, follow_redirects=True
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ImageSourceError(
                    f"the URL returned {content_type or 'an unknown type'}, not an image",
                    details={"url": url},
                )
            written = 0
            with destination.open("wb") as handle:
                for chunk in response.iter_bytes():
                    written += len(chunk)
                    if written > limit:
                        raise ImageSourceError(
                            f"image exceeds the {settings.server.max_upload_mb}MB limit",
                            details={"url": url},
                        )
                    handle.write(chunk)
    except ImageSourceError:
        raise
    except Exception as exc:
        raise ImageSourceError(f"could not fetch the image: {exc}", details={"url": url}) from exc
    return destination


def _resolve_image(
    workspace: RunWorkspace,
    settings: Settings,
    upload: UploadFile | None,
    image_url: str | None,
    image_path: str | None,
) -> tuple[Path, str, str | None]:
    """Upload beats URL beats explicit path beats the configured sample."""
    target = workspace.path_for("input", "original")

    if upload is not None and upload.filename:
        suffix = Path(upload.filename).suffix.lower() or ".png"
        if suffix not in IMAGE_SUFFIXES:
            raise InvalidRequestError(f"unsupported image type {suffix}")
        destination = target.with_suffix(suffix)
        with destination.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        return destination, "upload", upload.filename

    if image_url:
        suffix = Path(httpx.URL(image_url).path).suffix.lower()
        destination = target.with_suffix(suffix if suffix in IMAGE_SUFFIXES else ".png")
        return _fetch_image(image_url, destination, settings), "url", image_url

    if image_path:
        source = Path(image_path).expanduser()
        if not source.exists():
            raise ImageSourceError(f"image not found: {source}")
        return source, "path", str(source)

    if settings.sample_image and Path(settings.sample_image).exists():
        return Path(settings.sample_image), "sample", str(settings.sample_image)

    raise ImageSourceError(
        "no image supplied - provide an upload, an image_url, an image_path, "
        "or configure AIHAND_SAMPLE_IMAGE"
    )


def _parse_steps(raw: Any) -> list[str]:
    """Steps arrive as a JSON array, repeated form fields, or newline-separated text."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(item) for item in raw]
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
    return [line.strip() for line in text.splitlines() if line.strip()]


# -------------------------------------------------------------------- routes


@router.post("", response_model=PlanCreatedResponse, status_code=202, summary="Plan a task")
async def create_plan(
    request: Request,
    task: str | None = Form(None),
    mode: str = Form("autonomous"),
    steps: list[str] | None = Form(None),
    image_url: str | None = Form(None),
    image_path: str | None = Form(None),
    embodiment: str | None = Form(None),
    image: UploadFile | None = File(None),
    settings: Settings = Depends(get_settings),
    registry: RunRegistry = Depends(get_registry),
    pipeline: PlanningPipeline = Depends(get_pipeline),
) -> PlanCreatedResponse:
    """Accept a request in either multipart or JSON form and start planning."""
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = PlanCreateRequest.model_validate(await request.json())
        except PydanticValidationError as exc:
            # surface schema problems as the service's own error shape, not a 500
            raise InvalidRequestError(
                "the request body is not a valid plan request",
                details={"errors": exc.errors(include_url=False)},
            ) from exc
        task, mode = body.task, body.mode
        steps, image_url, image_path = body.steps, body.image_url, body.image_path
        embodiment = body.embodiment
        image = None

    if not task or not task.strip():
        raise InvalidRequestError("task is required")

    # Fail fast on an unknown robot. Validating it here means the caller learns
    # immediately, instead of getting a run id for work that cannot succeed.
    if embodiment:
        get_profile(embodiment)

    record = registry.create(
        PlanRequest(task=task.strip(), image_path="", mode=mode, steps=_parse_steps(steps),
                    embodiment=embodiment)
    )
    # Resolving an image does blocking work - a socket read for a URL, a file copy for an
    # upload. Running it inline would block the event loop for every other request, and
    # a URL pointing back at this service would deadlock outright.
    resolved, source, reference = await run_in_threadpool(
        _resolve_image, record.workspace, settings, image, image_url, image_path
    )
    record.request.image_path = str(resolved)
    record.request.image_source = source
    record.request.source_reference = reference

    def _run() -> None:
        record.status = "running"
        try:
            record.complete(pipeline.run(record))
        except Exception as exc:
            log.error(f"run {record.id} failed: {exc}")
            record.reporter.error(str(exc))
            record.fail(exc)

    threading.Thread(target=_run, name=f"plan-{record.id}", daemon=True).start()
    log.stage(f"accepted run {record.id}: {task!r} ({record.request.mode})")

    base = f"/api/v1/plans/{record.id}"
    return PlanCreatedResponse(
        run_id=record.id,
        status="queued",
        mode=record.request.mode,
        links={"self": base, "events": f"{base}/events", "artifacts": f"{base}/artifacts"},
    )


@router.get("", summary="Recent runs")
def list_plans(
    limit: int = 12,
    registry: RunRegistry = Depends(get_registry),
) -> dict[str, Any]:
    """In-memory runs first, then anything else still on disk."""
    live = registry.recent(limit)
    known = {run["run_id"] for run in live}
    for manifest in recent_runs(limit):
        run_id = manifest.get("run_id")
        if run_id and run_id not in known:
            live.append(
                {
                    "run_id": run_id,
                    "status": manifest.get("status", "done"),
                    "stage": "export",
                    "task": manifest.get("task", ""),
                    "mode": (manifest.get("request") or {}).get("mode", "autonomous"),
                    "elapsed": (manifest.get("timings") or {}).get("total_seconds", 0.0),
                    "error": None,
                }
            )
    return {"runs": live[:limit]}


@router.get("/{run_id}", summary="Plan result")
def get_plan(run_id: str, registry: RunRegistry = Depends(get_registry)) -> Any:
    """200 with the result, 202 while running, or the failure with its error code.

    This endpoint is the authoritative completion signal - clients should poll it rather
    than relying on the event stream.
    """
    record = registry.get(run_id)
    if record is None:
        workspace = RunWorkspace.locate(run_id)
        manifest = workspace.read_manifest() if workspace else None
        if manifest is None:
            raise RunNotFoundError(f"no run with id {run_id}")
        return {"run_id": run_id, "status": manifest.get("status", "done"), "manifest": manifest}

    if record.status == "error":
        return JSONResponse(
            status_code=500,
            content={"run_id": run_id, "status": "error", **(record.error or {})},
        )
    if record.result is None:
        return JSONResponse(
            status_code=202,
            content={
                "run_id": run_id,
                "status": record.status,
                "stage": record.stage,
                "elapsed": record.elapsed,
            },
        )
    return record.result


@router.get("/{run_id}/events", summary="Progress stream (SSE)")
async def stream_events(run_id: str, registry: RunRegistry = Depends(get_registry)) -> StreamingResponse:
    record = registry.get(run_id)
    if record is None:
        raise RunNotFoundError(f"no run with id {run_id}")
    return StreamingResponse(
        event_stream(record),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/{run_id}/artifacts", summary="Files this run produced")
def get_artifacts(run_id: str, registry: RunRegistry = Depends(get_registry)) -> dict[str, Any]:
    record: RunRecord | None = registry.get(run_id)
    workspace = record.workspace if record else RunWorkspace.locate(run_id)
    if workspace is None:
        raise RunNotFoundError(f"no run with id {run_id}")
    manifest = workspace.read_manifest() or {}
    return {
        "run_id": run_id,
        "directory": str(workspace.root),
        "artifacts": manifest.get("artifacts") or workspace.artifact_index(f"/artifacts/{run_id}"),
    }
