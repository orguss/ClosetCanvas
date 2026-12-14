"""FastAPI entrypoint for the recommender API and the built UI.

Run: uv run --locked fastapi dev app/recommender_main.py
This app does not import app/config.py, so it needs no HF_TOKEN.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.recommender_routes import register_error_handlers, router
from app.api.sim_routes import register_sim_error_handlers
from app.api.sim_routes import router as sim_router
from app.recommender_settings import RecommenderSettings
from app.services.recommender_service import RecommenderService
from app.services.sim_runs import SimRunManager


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: RecommenderSettings = app.state.settings
    service = RecommenderService.from_settings(settings)
    app.state.recommender_service = service
    app.state.sim_runs = SimRunManager(service.catalog)
    yield


def create_app(settings: RecommenderSettings | None = None) -> FastAPI:
    resolved = settings or RecommenderSettings()
    app = FastAPI(title="ClosetCanvas recommender", lifespan=lifespan)
    app.state.settings = resolved

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    app.include_router(sim_router)
    register_error_handlers(app)
    register_sim_error_handlers(app)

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
