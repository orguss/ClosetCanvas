"""HTTP routes for users, slates, rankings, history and catalog items."""

from __future__ import annotations

import math
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.recommender_schemas import (
    HistoryResponse,
    HistoryRound,
    ProductResponse,
    RankingRequest,
    RankingResponse,
    SlateItem,
    SlateRequest,
    SlateResponse,
    UserCreated,
    UserDiagnostics,
    UserSummary,
)
from app.services.recommender_service import (
    ConflictError,
    InvalidRankingError,
    InvalidRequestError,
    NotFoundError,
    RecommenderService,
)

router = APIRouter(prefix="/api/v1")


def get_service(request: Request) -> RecommenderService:
    """Return the service built in the app lifespan. Tests override this."""
    return request.app.state.recommender_service


ServiceDep = Annotated[RecommenderService, Depends(get_service)]


def _slate_response(
    service: RecommenderService,
    user_id: str,
    department: str | None,
) -> SlateResponse:
    slate, display_order = service.recommend(user_id, department=department)
    state = service.user_state(user_id)
    items = []
    for position, product_id in enumerate(display_order):
        product = service.product(product_id)
        items.append(
            SlateItem(
                product_id=product_id,
                position=position,
                title=product["title"],
                clothing_type=product["clothing_type"],
                department=product["department"],
                image_url=product["image_url"],
            )
        )
    return SlateResponse(
        recommendation_id=slate.recommendation_id,
        round=state.interaction_count + 1,
        items=items,
    )


@router.post("/users", response_model=UserCreated, status_code=201)
def create_user(service: ServiceDep) -> UserCreated:
    return UserCreated(user_id=service.create_user())


@router.post("/users/{user_id}/slates", response_model=SlateResponse)
def create_slate(
    user_id: str,
    service: ServiceDep,
    body: SlateRequest | None = None,
) -> SlateResponse:
    department = body.department if body else None
    return _slate_response(service, user_id, department)


@router.post(
    "/slates/{recommendation_id}/ranking",
    response_model=RankingResponse,
)
def submit_ranking(
    recommendation_id: str,
    body: RankingRequest,
    service: ServiceDep,
) -> RankingResponse:
    result = service.submit_ranking(
        body.user_id,
        recommendation_id,
        tuple(body.ranked_product_ids),
    )
    next_slate = None
    if body.next_slate:
        next_slate = _slate_response(service, body.user_id, body.department)
    return RankingResponse(
        round_count=result.round_count,
        duplicate=result.duplicate,
        next_slate=next_slate,
    )


@router.get("/users/{user_id}", response_model=UserSummary)
def get_user(user_id: str, service: ServiceDep) -> UserSummary:
    state = service.user_state(user_id)
    norm = math.sqrt(sum(value * value for value in state.preference))
    return UserSummary(
        user_id=user_id,
        round_count=state.interaction_count,
        diagnostics=UserDiagnostics(
            preference_norm=norm,
            updated_at=state.updated_at.isoformat() if state.updated_at else None,
        ),
    )


@router.get("/users/{user_id}/history", response_model=HistoryResponse)
def get_history(user_id: str, service: ServiceDep) -> HistoryResponse:
    rounds = [HistoryRound(**entry) for entry in service.history(user_id)]
    return HistoryResponse(user_id=user_id, rounds=rounds)


@router.get("/catalog/map")
def get_catalog_map(service: ServiceDep) -> dict[str, list[dict[str, object]]]:
    return {"items": service.catalog_map()}


@router.get("/users/{user_id}/top-picks")
def get_top_picks(user_id: str, service: ServiceDep) -> dict[str, object]:
    return service.top_picks(user_id)


@router.get("/users/{user_id}/progress")
def get_progress(user_id: str, service: ServiceDep) -> dict[str, object]:
    return service.progress(user_id)


@router.get("/catalog/{product_id}", response_model=ProductResponse)
def get_product(product_id: str, service: ServiceDep) -> ProductResponse:
    return ProductResponse(**service.product(product_id))


def register_error_handlers(app: FastAPI) -> None:
    """Map service errors to HTTP status codes."""

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InvalidRankingError)
    async def _invalid(_: Request, exc: InvalidRankingError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(InvalidRequestError)
    async def _invalid_request(_: Request, exc: InvalidRequestError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})
