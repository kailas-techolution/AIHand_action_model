"""Model lifecycle: preload weights so the first plan is not the slow one."""

from __future__ import annotations

import threading

from fastapi import APIRouter, Depends

from ...pipeline.orchestrator import PlanningPipeline
from .. import state
from ..deps import get_pipeline
from ..schemas import WarmupResponse

router = APIRouter()


@router.post("/warmup", response_model=WarmupResponse, summary="Preload models")
def warmup(pipeline: PlanningPipeline = Depends(get_pipeline)) -> WarmupResponse:
    if pipeline.ready:
        return WarmupResponse(status="ready")
    if state.warmup_state["running"]:
        return WarmupResponse(status="loading", log=state.warmup_state["log"][-20:])

    def _load() -> None:
        state.warmup_state.update(running=True, error=None, log=[])
        try:
            pipeline.warmup(lambda message, **kw: state.warmup_state["log"].append(str(message)))
        except Exception as exc:
            state.warmup_state["error"] = str(exc)
        finally:
            state.warmup_state["running"] = False

    threading.Thread(target=_load, name="warmup", daemon=True).start()
    return WarmupResponse(status="loading")


@router.get("/warmup", response_model=WarmupResponse, summary="Warmup progress")
def warmup_status(pipeline: PlanningPipeline = Depends(get_pipeline)) -> WarmupResponse:
    if pipeline.ready:
        return WarmupResponse(status="ready", log=state.warmup_state["log"][-20:])
    status = "loading" if state.warmup_state["running"] else "idle"
    return WarmupResponse(
        status=status,
        log=state.warmup_state["log"][-20:],
        error=state.warmup_state["error"],
    )
