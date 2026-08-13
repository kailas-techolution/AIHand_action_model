"""Run lifecycle and registry.

A run is created immediately and executed on a worker thread, so the API can answer with
a run id in milliseconds. Its record holds the progress reporter (live events), the
workspace (artefacts on disk) and the final result.

Completion is discoverable two independent ways: the event stream and the record's
status. That redundancy is deliberate - a UI that can only learn about completion from a
streamed message hangs when the browser deprioritises a background tab.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.progress import ProgressReporter
from ..core.settings import Settings, get_settings
from ..core.workspace import RunWorkspace

Status = Literal["queued", "running", "done", "error"]


@dataclass
class PlanRequest:
    """Everything needed to plan, independent of how it arrived."""

    task: str
    image_path: str
    mode: str = "autonomous"
    steps: list[str] = field(default_factory=list)
    embodiment: str | None = None
    image_source: str = "upload"
    source_reference: str | None = None

    def __post_init__(self) -> None:
        self.steps = [s.strip() for s in (self.steps or []) if s and s.strip()]
        # supplying a breakdown *is* the request to run guided
        self.mode = "guided" if self.steps else (self.mode or "autonomous")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "mode": self.mode,
            "steps": self.steps,
            "embodiment": self.embodiment,
            "image_source": self.image_source,
            "source_reference": self.source_reference,
        }


@dataclass
class RunRecord:
    """One planning run."""

    id: str
    request: PlanRequest
    workspace: RunWorkspace
    reporter: ProgressReporter
    status: Status = "queued"
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None

    @property
    def stage(self) -> str:
        return self.reporter.stage

    @property
    def elapsed(self) -> float:
        return round((self.finished or time.time()) - self.created, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "run_id": self.id,
            "status": self.status,
            "stage": self.stage,
            "task": self.request.task,
            "mode": self.request.mode,
            "elapsed": self.elapsed,
            "error": self.error,
        }

    def fail(self, error: Exception) -> None:
        from ..core.errors import CamError

        self.status = "error"
        self.error = (
            error.to_dict()
            if isinstance(error, CamError)
            else {"code": "internal_error", "message": str(error), "details": {}}
        )
        self.finished = time.time()
        self.reporter.release()

    def complete(self, result: dict[str, Any]) -> None:
        self.result = result
        self.status = "done"
        self.finished = time.time()
        self.reporter.release()


class RunRegistry:
    """In-memory index of recent runs. Artefacts on disk are the durable record."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._runs: dict[str, RunRecord] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()

    def create(self, request: PlanRequest) -> RunRecord:
        run_id = uuid.uuid4().hex[:12]
        workspace = RunWorkspace.create(run_id, self.settings)
        reporter = ProgressReporter(run_id)
        reporter.add_sink(workspace.append_log)
        record = RunRecord(id=run_id, request=request, workspace=workspace, reporter=reporter)
        with self._lock:
            self._runs[run_id] = record
            self._order.append(run_id)
            while len(self._order) > self.settings.keep_runs:
                self._runs.pop(self._order.pop(0), None)
        return record

    def get(self, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    def recent(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._order[-limit:]))
        return [self._runs[i].snapshot() for i in ids if i in self._runs]
