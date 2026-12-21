"""FastAPI entrypoint for the local recommender API and the built UI.

Run: make dev (binds 127.0.0.1). This app does not import app/config.py, so it
needs no HF_TOKEN.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.recommender_routes import register_error_handlers, router
from app.api.sim_routes import register_sim_error_handlers
from app.api.sim_routes import router as sim_router
from app.logging_config import configure_logging, get_logger
from app.recommender_settings import RecommenderSettings
from app.services.recommender_service import RecommenderService
from app.services.sim_runs import SimRunManager

_access = get_logger()


def _assert_single_worker() -> None:
    """Session state is process-local. More than one worker would split it."""
    workers = int(os.environ.get("WEB_CONCURRENCY", "1") or "1")
    if workers > 1:
        raise RuntimeError("Run one worker: session state is process-local.")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _assert_single_worker()
    settings: RecommenderSettings = app.state.settings
    service = RecommenderService.from_settings(settings)
    service.clear_sessions()
    app.state.recommender_service = service
    app.state.sim_runs = SimRunManager(service.catalog)
    try:
        yield
    finally:
        service.clear_sessions()


def create_app(settings: RecommenderSettings | None = None) -> FastAPI:
    resolved = settings or RecommenderSettings()
    configure_logging()
    app = FastAPI(title="Closet Canvas recommender", lifespan=lifespan)
    app.state.settings = resolved

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def access_log(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        # Log the route template, never the raw path: paths carry session IDs.
        _access.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "route": getattr(route, "path", "unmatched"),
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        response.headers["X-Request-ID"] = request_id
        return response

    app.include_router(router)
    if resolved.sim_enabled:
        app.include_router(sim_router)
        register_sim_error_handlers(app)
    register_error_handlers(app)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    image_dir = Path(resolved.image_dir)
    if image_dir.is_dir():
        app.mount("/static/images", StaticFiles(directory=image_dir), name="images")

    ui_dir = Path(resolved.ui_dist_dir)
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

    return app


app = create_app()
