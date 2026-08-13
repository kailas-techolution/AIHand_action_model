"""Dependency providers.

Module-level singletons behind ``get_x()`` functions consumed with ``Depends`` - the same
pattern used elsewhere in this codebase's sibling services. No DI framework.
"""

from __future__ import annotations

from fastapi import HTTPException, status

from ..core.settings import Settings, get_settings as _get_settings
from ..embodiment.profile import EmbodimentProfile
from ..embodiment.registry import get_profile as _get_profile
from ..pipeline.orchestrator import PlanningPipeline
from ..pipeline.runs import RunRegistry
from . import state


def get_settings() -> Settings:
    return _get_settings()


def get_profile(name: str | None = None) -> EmbodimentProfile:
    return _get_profile(name)


def get_pipeline() -> PlanningPipeline:
    """The planner, created on first use.

    Construction is cheap - model weights load lazily inside the pipeline - so a cold
    service still answers /health and /embodiments immediately.
    """
    if state.pipeline is None:
        with state.init_lock:
            if state.pipeline is None:
                try:
                    state.pipeline = PlanningPipeline()
                except Exception as exc:
                    state.startup_error = str(exc)
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={"message": "planner unavailable", "startup_error": str(exc)},
                    ) from exc
    return state.pipeline


def get_registry() -> RunRegistry:
    if state.registry is None:
        with state.init_lock:
            if state.registry is None:
                state.registry = RunRegistry()
    return state.registry
