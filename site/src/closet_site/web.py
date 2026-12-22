"""The live web app: the API, product photos and the built UI.

Run: make dev (binds 127.0.0.1). The app refuses to start without CC_DATABASE_URL.
"""

from __future__ import annotations

import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from closet_shared.catalog import load_products
from closet_shared.db import DatabaseSettings, connect
from closet_site.recommendation import (
    PostgresSessions,
    RecommenderService,
    RecommenderSettings,
    register_error_handlers,
    router,
)
from closet_site.structured_logging import configure_logging, get_logger

_access = get_logger()

Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: RecommenderSettings = app.state.settings
    engine = connect(DatabaseSettings().database_url)
    app.state.recommender_service = RecommenderService(
        catalog=load_products(engine),
        settings=settings,
        sessions=PostgresSessions(engine),
        salt=secrets.token_bytes(32),
    )
    # uvicorn's own access log prints raw paths, which carry session IDs.
    logging.getLogger("uvicorn.access").disabled = True
    try:
        yield
    finally:
        engine.dispose()


def create_app(
    settings: RecommenderSettings | None = None,
    *,
    lifespan: Lifespan = lifespan,
    extra_routers: Sequence[APIRouter] = (),
) -> FastAPI:
    """Build the app. The lab passes its own lifespan and routes to extend it."""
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
    # Before the UI, whose mount at / catches every path no route has taken.
    for extra in extra_routers:
        app.include_router(extra)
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
