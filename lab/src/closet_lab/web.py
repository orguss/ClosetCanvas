"""The live app plus the simulator's routes, for development. Run: make lab"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from closet_lab.evaluation import (
    SimRunManager,
    register_sim_error_handlers,
)
from closet_lab.evaluation import router as sim_router
from closet_shared.catalog import active_products
from closet_site import web as site
from closet_site.recommendation import RecommenderSettings


def _assert_single_worker() -> None:
    """Simulator runs live in one process's memory, so workers would not share them."""
    workers = int(os.environ.get("WEB_CONCURRENCY", "1") or "1")
    if workers > 1:
        raise RuntimeError("Run one worker: simulator runs are process-local.")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _assert_single_worker()
    async with site.lifespan(app):
        app.state.sim_runs = SimRunManager(
            active_products(app.state.recommender_service.catalog)
        )
        yield


def create_app(settings: RecommenderSettings | None = None) -> FastAPI:
    app = site.create_app(settings, lifespan=lifespan, extra_routers=(sim_router,))
    register_sim_error_handlers(app)
    return app


app = create_app()
