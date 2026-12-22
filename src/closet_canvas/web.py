"""The Closet Canvas web app: recommender API, simulator, sizing jobs and the built UI.

Run: make dev (binds 127.0.0.1). The app refuses to start without CC_DATABASE_URL. The
sizing routes load only when CC_SIZING_ENABLED is set, and then HF_TOKEN is required too.
"""

from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from closet_canvas.catalog import active_products, load_products
from closet_canvas.evaluation import SimRunManager, register_sim_error_handlers
from closet_canvas.evaluation import router as sim_router
from closet_canvas.platform import (
    DatabaseSettings,
    configure_logging,
    connect,
    get_logger,
)
from closet_canvas.recommendation import (
    PostgresSessions,
    RecommenderService,
    RecommenderSettings,
    register_error_handlers,
    router,
)

_access = get_logger()


def _assert_single_worker() -> None:
    """Simulator runs live in one process's memory, so workers would not share them."""
    workers = int(os.environ.get("WEB_CONCURRENCY", "1") or "1")
    if workers > 1:
        raise RuntimeError(
            "Run one worker, or set CC_SIM_ENABLED=false: simulator runs are "
            "process-local."
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: RecommenderSettings = app.state.settings
    if settings.sim_enabled:
        _assert_single_worker()
    engine = connect(DatabaseSettings().database_url)
    catalog = load_products(engine)
    app.state.recommender_service = RecommenderService(
        catalog=catalog,
        settings=settings,
        sessions=PostgresSessions(engine),
        salt=secrets.token_bytes(32),
    )
    app.state.sim_runs = SimRunManager(active_products(catalog))
    # uvicorn's own access log prints raw paths, which carry session IDs.
    logging.getLogger("uvicorn.access").disabled = True
    try:
        yield
    finally:
        engine.dispose()


def create_app(settings: RecommenderSettings | None = None) -> FastAPI:
    resolved = settings or RecommenderSettings()
    configure_logging()
    app = FastAPI(title="Closet Canvas", lifespan=lifespan)
    app.state.settings = resolved

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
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
    if resolved.sizing_enabled:
        # Imported here: the sizing modules load PaddleOCR and litellm.
        from closet_canvas.sizing import require_hf_token
        from closet_canvas.sizing import router as sizing_router

        require_hf_token()
        app.include_router(sizing_router)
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
