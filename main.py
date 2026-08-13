"""Cognitive Action Model - service entrypoint.

    python main.py                 # serve on the configured host/port
    python main.py --reload        # development

Everything the service can do is exposed over HTTP; the page at / is a test client for
those endpoints. See docs/API.md, or /docs for the generated reference.
"""

from __future__ import annotations

import argparse

from cognitive_action_model.core.settings import get_settings
from cognitive_action_model.version import __version__


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=f"{settings.service_name} {__version__}")
    parser.add_argument("--host", default=settings.server.host)
    parser.add_argument("--port", type=int, default=settings.server.port)
    parser.add_argument("--reload", action="store_true", help="restart on code changes")
    parser.add_argument("--log-level", default=settings.log_level.lower())
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    uvicorn.run(
        "cognitive_action_model.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
