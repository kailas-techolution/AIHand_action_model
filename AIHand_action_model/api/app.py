"""Application factory.

Composition only: settings, logging, error handling, routes and static mounts. Nothing
here knows how planning works.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..core.errors import CamError
from ..core.logging import banner, configure_logging, get_logger
from ..core.settings import get_settings
from ..version import __version__
from .router import api_router

API_PREFIX = "/api/v1"


def setup_exception_handlers(app: FastAPI) -> None:
    """Uniform error bodies: every failure carries a stable `code`."""
    log = get_logger("api")

    @app.exception_handler(CamError)
    async def _cam_error(request: Request, exc: CamError) -> JSONResponse:
        if exc.status_code >= 500:
            log.error(f"{exc.code}: {exc.message}")
        else:
            log.issue(f"{exc.code}: {exc.message}")
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": "http_error", "message": str(exc.detail), "details": {}},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "code": "validation_error",
                "message": "the request did not match the expected shape",
                "details": {"errors": exc.errors()},
            },
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error(f"unhandled {type(exc).__name__}: {exc}")
        return JSONResponse(
            status_code=500,
            content={"code": "internal_error", "message": str(exc), "details": {}},
        )


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging()
    log = get_logger("api")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        banner(
            {
                "version": __version__,
                "embodiment": settings.embodiment,
                "profile": str(settings.profile_path),
                "output": str(settings.output_dir),
                "docs": f"http://127.0.0.1:{settings.server.port}/docs",
                "test UI": f"http://127.0.0.1:{settings.server.port}/",
            },
            title=settings.service_name,
        )
        if settings.server.warmup_on_start:
            import threading

            from .deps import get_pipeline

            threading.Thread(
                target=lambda: get_pipeline().warmup(lambda m, **k: log.metric(str(m))),
                name="warmup-on-start",
                daemon=True,
            ).start()
        yield

    app = FastAPI(
        title=settings.service_name,
        version=__version__,
        description=(
            "Grounded action planning for multi-manipulator robots. The robot is supplied "
            "as an embodiment profile, so the same service plans for different machines."
        ),
        openapi_url=f"{API_PREFIX}/openapi.json",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router, prefix=API_PREFIX)
    setup_exception_handlers(app)

    # artefacts are served so the plan's image URLs resolve in a browser
    settings.ensure_directories()
    app.mount("/artifacts", StaticFiles(directory=str(settings.runs_dir)), name="artifacts")

    static_dir = settings.project_root / "static"
    templates_dir = settings.project_root / "templates"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    if templates_dir.exists():
        @app.get("/", include_in_schema=False)
        async def index() -> "FileResponse":  # noqa: F821
            from fastapi.responses import FileResponse

            return FileResponse(templates_dir / "index.html")

    return app
