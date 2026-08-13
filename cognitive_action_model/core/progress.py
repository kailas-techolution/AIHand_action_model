"""Progress reporting.

Pipeline stages know nothing about HTTP, the console or SSE. They call a
:class:`ProgressReporter`, which fans the event out to every attached sink: the
categorised console logger, the run's JSONL log, and any live API subscribers.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .logging import Category, CamLogger, get_logger

#: A sink receives every event as a plain dict.
Sink = Callable[[dict[str, Any]], None]


@dataclass
class ProgressEvent:
    sequence: int
    elapsed: float
    category: str
    stage: str
    message: str
    data: dict[str, Any] | None = None
    artifact: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seq": self.sequence,
            "t": round(self.elapsed, 2),
            "category": self.category,
            "stage": self.stage,
            "message": self.message,
        }
        if self.data:
            payload["data"] = self.data
        if self.artifact:
            payload["artifact"] = self.artifact
        return payload


class ProgressReporter:
    """Thread-safe event bus for one run.

    Consumers wait on :meth:`wait_for` rather than polling, and every event is
    retained so a late subscriber can replay the run from the beginning.
    """

    def __init__(self, run_id: str, logger: CamLogger | None = None) -> None:
        self.run_id = run_id
        self.started = time.time()
        self.stage = "queued"
        self.events: list[ProgressEvent] = []
        self._sinks: list[Sink] = []
        self._condition = threading.Condition()
        self._log = (logger or get_logger()).bind(run_id)

    # -- wiring -----------------------------------------------------------

    def add_sink(self, sink: Sink) -> None:
        self._sinks.append(sink)

    # -- emission ---------------------------------------------------------

    def emit(
        self,
        category: Category,
        message: str,
        *,
        data: dict[str, Any] | None = None,
        artifact: Any | None = None,
        stage: str | None = None,
    ) -> ProgressEvent:
        with self._condition:
            event = ProgressEvent(
                sequence=len(self.events),
                elapsed=time.time() - self.started,
                category=category.value,
                stage=stage or self.stage,
                message=message,
                data=data,
                artifact=str(artifact) if artifact else None,
            )
            self.events.append(event)
            self._condition.notify_all()

        self._log.emit(category, message, data=data, artifact=artifact, stage=event.stage)
        payload = event.to_dict()
        for sink in list(self._sinks):
            try:
                sink(payload)
            except Exception:  # a broken sink must never break the run
                continue
        return event

    # -- category shortcuts ----------------------------------------------

    def begin_stage(self, stage: str, message: str | None = None) -> ProgressEvent:
        self.stage = stage
        return self.emit(Category.STAGE, message or stage.replace("_", " "), stage=stage)

    def result(self, message: str, **kw: Any) -> ProgressEvent:
        return self.emit(Category.RESULT, message, **kw)

    def metric(self, message: str, **kw: Any) -> ProgressEvent:
        return self.emit(Category.METRIC, message, **kw)

    def issue(self, message: str, **kw: Any) -> ProgressEvent:
        return self.emit(Category.ISSUE, message, **kw)

    def warning(self, message: str, **kw: Any) -> ProgressEvent:
        return self.emit(Category.WARNING, message, **kw)

    def error(self, message: str, **kw: Any) -> ProgressEvent:
        return self.emit(Category.ERROR, message, **kw)

    def debug(self, message: str, **kw: Any) -> ProgressEvent:
        return self.emit(Category.DEBUG, message, **kw)

    # -- subscription -----------------------------------------------------

    def wait_for(self, index: int, timeout: float = 15.0) -> bool:
        """Block until event `index` exists. False on timeout."""
        with self._condition:
            if index < len(self.events):
                return True
            return self._condition.wait(timeout)

    def replay(self, start: int = 0) -> Iterator[dict[str, Any]]:
        for event in self.events[start:]:
            yield event.to_dict()

    def release(self) -> None:
        """Wake every waiter - call when the run finishes, however it finished."""
        with self._condition:
            self._condition.notify_all()

    def as_callable(self) -> Callable[..., None]:
        """Adapter for helpers that take a plain ``progress(message)`` callback."""

        def report(message: str, category: Category = Category.DEBUG, **kw: Any) -> None:
            self.emit(category, message, **kw)

        return report


@dataclass
class NullProgress:
    """No-op reporter for library use and tests."""

    run_id: str = "offline"
    events: list[ProgressEvent] = field(default_factory=list)

    def emit(self, *args: Any, **kwargs: Any) -> None:
        return None

    begin_stage = result = metric = issue = warning = error = debug = emit

    def add_sink(self, sink: Sink) -> None:
        return None

    def wait_for(self, index: int, timeout: float = 0.0) -> bool:
        return True

    def release(self) -> None:
        return None

    def as_callable(self) -> Callable[..., None]:
        return lambda *args, **kwargs: None
