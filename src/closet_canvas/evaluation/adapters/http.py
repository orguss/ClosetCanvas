"""Simulator run endpoints: start a run, poll status, stream rounds (SSE), read curves."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from closet_canvas.evaluation.adapters.schemas import (
    SimRunCreated,
    SimRunRequest,
    SimRunStatus,
)
from closet_canvas.evaluation.application.benchmark import BenchmarkConfig
from closet_canvas.evaluation.application.sim_runs import (
    RunNotReadyError,
    SimRun,
    SimRunManager,
    UnknownRunError,
)

router = APIRouter(prefix="/api/v1/sim")
POLL_SECONDS = 0.2
TERMINAL_EVENTS = frozenset({"done", "error"})


def get_sim_manager(request: Request) -> SimRunManager:
    """Return the manager built in the app lifespan. Tests override this."""
    return request.app.state.sim_runs


SimManagerDep = Annotated[SimRunManager, Depends(get_sim_manager)]


def get_existing_run(run_id: str, manager: SimManagerDep) -> SimRun:
    """Resolve the run before the response starts, so an unknown ID is a 404, not a stream."""
    return manager.get(run_id)


RunDep = Annotated[SimRun, Depends(get_existing_run)]


@router.post("/runs", response_model=SimRunCreated, status_code=202)
def create_run(body: SimRunRequest, manager: SimManagerDep) -> SimRunCreated:
    try:
        config = BenchmarkConfig(
            personas=tuple(body.personas),
            policies=tuple(body.policies),
            users_per_persona=body.users,
            seeds=(body.seed,),
            rounds=body.rounds,
            bootstrap_resamples=200,
        )
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc)})
    run = manager.submit(config)
    return SimRunCreated(
        run_id=run.run_id, status=run.status, total_units=run.total_units
    )


@router.get("/runs/{run_id}", response_model=SimRunStatus)
def get_run(run_id: str, manager: SimManagerDep) -> SimRunStatus:
    run = manager.get(run_id)
    return SimRunStatus(
        run_id=run.run_id,
        status=run.status,
        completed_units=run.completed_units,
        total_units=run.total_units,
        error=run.error,
    )


@router.get(
    "/runs/{run_id}/events",
    response_class=EventSourceResponse,
)
async def stream_events(run: RunDep) -> AsyncIterable[ServerSentEvent]:
    index = 0

    while True:
        with run.lock:
            batch = run.events[index:]

        for event in batch:
            yield ServerSentEvent(data=event, event=event["type"], id=str(index))
            index += 1
            if event["type"] in TERMINAL_EVENTS:
                return

        await asyncio.sleep(POLL_SECONDS)


@router.get("/runs/{run_id}/results")
def get_results(run_id: str, manager: SimManagerDep) -> dict[str, Any]:
    return manager.results(run_id)


def register_sim_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(UnknownRunError)
    async def _unknown(_: Request, exc: UnknownRunError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(RunNotReadyError)
    async def _not_ready(_: Request, exc: RunNotReadyError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})
