"""Liveness and capability reporting."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from ...core.settings import Settings
from ...version import __version__
from .. import state
from ..deps import get_settings
from ..schemas import HealthResponse

router = APIRouter()


def _gpu_report() -> tuple[str, dict[str, Any] | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu", None
        free, total = torch.cuda.mem_get_info()
        return "cuda", {
            "name": torch.cuda.get_device_name(0),
            "total_gb": round(total / 1e9, 2),
            "free_gb": round(free / 1e9, 2),
            "used_gb": round((total - free) / 1e9, 2),
        }
    except Exception:
        return "unknown", None


@router.get("", response_model=HealthResponse, summary="Service health and model state")
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    device, gpu = _gpu_report()
    models: dict[str, Any] = {"loaded": False}
    if state.pipeline is not None:
        models = state.pipeline.info()
    return HealthResponse(
        status="ok" if state.startup_error is None else "degraded",
        service=settings.service_name,
        version=__version__,
        embodiment=settings.embodiment,
        device=device,
        gpu=gpu,
        models=models,
        output_dir=str(settings.output_dir),
        warmup={k: v for k, v in state.warmup_state.items() if k != "log"},
    )
