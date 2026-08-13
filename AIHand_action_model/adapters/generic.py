"""Robot-neutral output: the full plan, plus the surrounding run facts."""

from __future__ import annotations

from typing import Any

from ..models.plan import ActionPlan
from .base import OutputAdapter


class GenericAdapter(OutputAdapter):
    """A faithful dump. Nothing is summarised away, nothing is robot-specific."""

    name = "generic"

    def format(self, plan: ActionPlan, context: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "success",
            "data": {
                "run_id": context.get("run_id"),
                "task": context.get("task") or plan.task,
                "mode": context.get("mode"),
                "embodiment": context.get("embodiment"),
                "plan": plan.model_dump(mode="json"),
                "detections": context.get("detections") or [],
                "timings": context.get("timings") or {},
            },
        }
