"""Output adapters.

The same plan serialises differently for different consumers. An adapter is chosen by
``profile.output_adapter``, so adding a robot with its own downstream contract means
adding an adapter and naming it in that robot's profile - no change to the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..models.plan import ActionPlan


class OutputAdapter(ABC):
    """Formats a finished plan for one downstream consumer."""

    name: str = "adapter"

    @abstractmethod
    def format(self, plan: ActionPlan, context: dict[str, Any]) -> dict[str, Any]:
        """Serialise the plan.

        `context` carries run_id, task, mode, embodiment, timings and detections - the
        surrounding facts a consumer usually wants but the plan itself does not hold.
        """


_REGISTRY: dict[str, OutputAdapter] = {}


def register(adapter: OutputAdapter) -> OutputAdapter:
    _REGISTRY[adapter.name] = adapter
    return adapter


def get_adapter(name: str | None) -> OutputAdapter:
    """Look up an adapter, falling back to the robot-neutral one."""
    if name and name in _REGISTRY:
        return _REGISTRY[name]
    return _REGISTRY["generic"]


def available() -> list[str]:
    return sorted(_REGISTRY)
