"""Server-sent progress.

The stream carries PROGRESS ONLY. Completion is discovered by polling
``GET /plans/{run_id}``, which is the authoritative signal.

That separation is not stylistic. An earlier version delivered completion solely through
this stream, and when a browser deprioritised the tab the final message was never
dispatched - the UI waited forever on a run that had finished a minute earlier. Progress
may be missed; completion may not.
"""

from __future__ import annotations

import json
from typing import AsyncIterator

from ..core.logging import get_logger
from ..core.settings import get_settings
from ..pipeline.runs import RunRecord

log = get_logger("api.sse")


async def event_stream(record: RunRecord) -> AsyncIterator[str]:
    """Replay buffered events, then follow the run until it settles."""
    import anyio

    settings = get_settings()
    index = 0
    while True:
        while index < len(record.reporter.events):
            event = record.reporter.events[index]
            try:
                payload = json.dumps(event.to_dict())
            except (TypeError, ValueError) as exc:
                # one unserialisable payload must never kill the stream
                payload = json.dumps(
                    {
                        "seq": event.sequence,
                        "category": event.category,
                        "stage": event.stage,
                        "message": str(event.message),
                        "data_error": f"{type(exc).__name__}",
                    }
                )
            yield f"data: {payload}\n\n"
            index += 1

        if record.status in ("done", "error") and index >= len(record.reporter.events):
            final = {
                "category": "final",
                "status": record.status,
                "run_id": record.id,
                "error": record.error,
            }
            yield f"data: {json.dumps(final)}\n\n"
            log.debug(f"stream for {record.id} closed after {index} events")
            return

        settled = await anyio.to_thread.run_sync(
            record.reporter.wait_for, index, settings.server.sse_keepalive_s
        )
        if not settled:
            yield ": keepalive\n\n"
