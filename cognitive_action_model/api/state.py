"""Process-wide runtime state.

Models are expensive and must exist once per process. This module holds those handles and
nothing else - no logic - so the ownership is obvious and testable.
"""

from __future__ import annotations

import threading
from typing import Any

from ..pipeline.orchestrator import PlanningPipeline
from ..pipeline.runs import RunRegistry

pipeline: PlanningPipeline | None = None
registry: RunRegistry | None = None
startup_error: str | None = None
warmup_state: dict[str, Any] = {"running": False, "error": None, "log": []}

#: Serialises lazy initialisation across concurrent requests.
init_lock = threading.Lock()
