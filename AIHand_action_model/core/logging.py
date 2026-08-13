"""Categorised, coloured console logging with clickable artefact links.

Every line the service prints is classified, so a terminal session can be read at a
glance and grepped by category:

    STAGE    a pipeline stage started
    RESULT   something was produced - carries an OSC-8 hyperlink to the artefact
    METRIC   a measurement (timing, count)
    ISSUE    the run continues but the outcome is compromised
    WARNING  something unexpected that was handled
    ERROR    the run failed
    DEBUG    detail for diagnosis

Set ``AIHAND_LOG_JSON=true`` to emit one JSON object per line instead, for log shipping.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from rich.console import Console
from rich.logging import RichHandler
from rich.style import Style
from rich.text import Text
from rich.theme import Theme

from .settings import get_settings

LOGGER_NAME = "aihand"


class Category(str, Enum):
    """How a log line should be read."""

    STAGE = "STAGE"
    RESULT = "RESULT"
    METRIC = "METRIC"
    ISSUE = "ISSUE"
    WARNING = "WARNING"
    ERROR = "ERROR"
    DEBUG = "DEBUG"


CATEGORY_STYLE: dict[Category, str] = {
    Category.STAGE: "bold cyan",
    Category.RESULT: "bold green",
    Category.METRIC: "dim white",
    Category.ISSUE: "bold yellow",
    Category.WARNING: "yellow",
    Category.ERROR: "bold red",
    Category.DEBUG: "dim",
}

CATEGORY_LEVEL: dict[Category, int] = {
    Category.STAGE: logging.INFO,
    Category.RESULT: logging.INFO,
    Category.METRIC: logging.INFO,
    Category.ISSUE: logging.WARNING,
    Category.WARNING: logging.WARNING,
    Category.ERROR: logging.ERROR,
    Category.DEBUG: logging.DEBUG,
}

THEME = Theme(
    {
        "aihand.stage": "bold cyan",
        "aihand.result": "bold green",
        "aihand.metric": "dim white",
        "aihand.issue": "bold yellow",
        "aihand.warning": "yellow",
        "aihand.error": "bold red",
        "aihand.debug": "dim",
        "aihand.link": "underline bright_blue",
    }
)

_console: Console | None = None
_configured = False


def console() -> Console:
    global _console
    if _console is None:
        _console = Console(theme=THEME, stderr=False, soft_wrap=False)
    return _console


def configure_logging(level: str | None = None, json_output: bool | None = None) -> None:
    """Install the handler. Safe to call more than once."""
    global _configured
    settings = get_settings()
    level = (level or settings.log_level).upper()
    json_output = settings.log_json if json_output is None else json_output

    root = logging.getLogger(LOGGER_NAME)
    root.setLevel(level)
    root.propagate = False
    for existing in list(root.handlers):
        root.removeHandler(existing)

    if json_output:
        handler: logging.Handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JsonFormatter())
    else:
        handler = RichHandler(
            console=console(),
            show_time=True,
            show_level=False,
            show_path=False,
            markup=False,
            rich_tracebacks=True,
            log_time_format="[%H:%M:%S]",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)

    # third-party noise stays out of the way
    for noisy in ("httpx", "urllib3", "PIL", "uvicorn.access", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "category": getattr(record, "category", Category.DEBUG.value),
            "message": record.getMessage(),
        }
        for key in ("run_id", "stage", "artifact", "data"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = str(value) if isinstance(value, Path) else value
        return json.dumps(payload, default=str)


def link_text(path: Path | str, label: str | None = None) -> Text:
    """A clickable artefact link as a Rich renderable.

    Rich emits the OSC-8 escape itself. Building the escape by hand and handing Rich the
    resulting string is much worse than it sounds: the console then has to measure and
    wrap text containing raw control codes, which is pathologically slow and once hung a
    run for minutes after the artefacts were already on disk.
    """
    settings = get_settings()
    target = Path(path).expanduser().resolve()
    text = Text(label or target.name)
    if settings.log_hyperlinks:
        text.stylize(Style(link=f"file://{target}", underline=True, color="bright_blue"))
    return text


def hyperlink(path: Path | str, label: str | None = None) -> str:
    """Plain-text form of an artefact path, for JSON logs and non-Rich output."""
    return str(Path(path).expanduser().resolve())


class CamLogger:
    """Thin category-aware wrapper over :mod:`logging`."""

    def __init__(self, name: str = LOGGER_NAME, run_id: str | None = None) -> None:
        if not _configured:
            configure_logging()
        self._log = logging.getLogger(name if name.startswith(LOGGER_NAME) else f"{LOGGER_NAME}.{name}")
        self.run_id = run_id

    def bind(self, run_id: str) -> "CamLogger":
        """A logger that stamps every line with this run id."""
        return CamLogger(self._log.name, run_id=run_id)

    # -- emission ---------------------------------------------------------

    def emit(
        self,
        category: Category,
        message: str,
        *,
        artifact: Path | str | None = None,
        data: dict[str, Any] | None = None,
        stage: str | None = None,
    ) -> None:
        settings = get_settings()
        extra = {"category": category.value, "stage": stage, "run_id": self.run_id}
        if artifact is not None:
            extra["artifact"] = str(artifact)
        if data:
            extra["data"] = data

        if settings.log_json:
            self._log.log(CATEGORY_LEVEL[category], message, extra=extra)
            return

        # a Rich renderable, so links and colours are Rich's problem, not string surgery
        line = Text()
        line.append(f"{category.value:<7} ", style=CATEGORY_STYLE[category])
        if self.run_id:
            line.append(f"{self.run_id[:8]} ", style="dim")
        line.append(message)
        if artifact is not None:
            line.append("  → ")
            line.append_text(link_text(artifact))
        self._log.log(CATEGORY_LEVEL[category], line, extra=extra)

    # -- category shortcuts ----------------------------------------------

    def stage(self, message: str, **kw: Any) -> None:
        self.emit(Category.STAGE, message, **kw)

    def result(self, message: str, **kw: Any) -> None:
        self.emit(Category.RESULT, message, **kw)

    def metric(self, message: str, **kw: Any) -> None:
        self.emit(Category.METRIC, message, **kw)

    def issue(self, message: str, **kw: Any) -> None:
        self.emit(Category.ISSUE, message, **kw)

    def warning(self, message: str, **kw: Any) -> None:
        self.emit(Category.WARNING, message, **kw)

    def error(self, message: str, **kw: Any) -> None:
        self.emit(Category.ERROR, message, **kw)

    def debug(self, message: str, **kw: Any) -> None:
        self.emit(Category.DEBUG, message, **kw)

    # -- timing -----------------------------------------------------------

    @contextmanager
    def timed(self, label: str, category: Category = Category.METRIC) -> Iterator[None]:
        """Log how long a block took."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.emit(category, f"{label} took {time.perf_counter() - started:.2f}s")


def get_logger(name: str = LOGGER_NAME, run_id: str | None = None) -> CamLogger:
    return CamLogger(name, run_id=run_id)


def banner(lines: dict[str, str], title: str | None = None) -> None:
    """Startup summary. Values that are paths become clickable."""
    settings = get_settings()
    if settings.log_json:
        get_logger().emit(Category.STAGE, title or "startup", data=lines)
        return
    out = console()
    if title:
        out.print(Text(title, style="bold cyan"))
    width = max((len(k) for k in lines), default=0)
    for key, value in lines.items():
        row = Text("  ")
        row.append(key.ljust(width), style="dim")
        row.append("  ")
        row.append_text(link_text(value, value) if _looks_like_path(value) else Text(str(value)))
        out.print(row)


def _looks_like_path(value: str) -> bool:
    try:
        return Path(value).exists()
    except (OSError, ValueError):
        return False
