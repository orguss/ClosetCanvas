"""HTTP routes for sessions, slates, rankings, picks and catalog items."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from closet_canvas.recommendation.adapters.schemas import (
    ConfigResponse,
    OnboardingRequest,
    OnboardingResponse,
    OnboardingResult,
    PicksResponse,
    ProductResponse,
    RankingRequest,
    RankingResponse,
    SessionCreated,
    SessionCreateRequest,
    SessionStatus,
    SlateItem,
    SlateRequest,
    SlateResponse,
    StopRequest,
)
from closet_canvas.recommendation.application.recommender_service import (
    ConflictError,
    InvalidRankingError,
    InvalidRequestError,
    NotFoundError,
    RecommenderService,
    SlateView,
)
from closet_canvas.recommendation.domain.settling import NO_CHANGE_TO_SETTLE, ROUND_CAP

router = APIRouter(prefix="/api/v1")


def get_service(request: Request) -> RecommenderService:
    """Return the service built in the app lifespan. Tests override this."""
    return request.app.state.recommender_service


ServiceDep = Annotated[RecommenderService, Depends(get_service)]


def _slate_response(service: RecommenderService, view: SlateView) -> SlateResponse:
    items = []
    for position, product_id in enumerate(view.product_ids):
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
        recommendation_id=view.recommendation_id,
        round=view.round_number,
        items=items,
    )


@router.get("/config", response_model=ConfigResponse)
def get_config(request: Request) -> ConfigResponse:
    settings = request.app.state.settings
    return ConfigResponse(
        sim_enabled=settings.sim_enabled,
        slate_size=settings.slate_size,
        round_cap=ROUND_CAP,
        no_change_to_settle=NO_CHANGE_TO_SETTLE,
    )


@router.post("/sessions", response_model=SessionCreated, status_code=201)
def create_session(
    service: ServiceDep,
    body: SessionCreateRequest | None = None,
) -> SessionCreated:
    session_id = service.create_session(
        department=body.department if body else None,
        onboard=body.onboard if body else False,
    )
    view = service.get_session(session_id)
    return SessionCreated(
        session_id=session_id,
        state=view.state,
        round_count=view.round_count,
    )


@router.get("/sessions/{session_id}", response_model=SessionStatus)
def get_session(session_id: str, service: ServiceDep) -> SessionStatus:
    view = service.get_session(session_id)
    pending = None
    if view.pending is not None:
        pending = _slate_response(service, view.pending)
    return SessionStatus(
        session_id=view.session_id,
        state=view.state,
        round_count=view.round_count,
        consecutive_no_change=view.consecutive_no_change,
        stop_reason=view.stop_reason,
        pending_slate=pending,
        department=view.department,
        onboarding_required=view.onboarding_required,
        ended=view.ended,
    )


@router.get("/sessions/{session_id}/onboarding", response_model=OnboardingResponse)
def get_onboarding(session_id: str, service: ServiceDep) -> OnboardingResponse:
    products = service.get_onboarding(session_id)
    return OnboardingResponse(
        items=[
            SlateItem(
                product_id=product["product_id"],
                position=position,
                title=product["title"],
                clothing_type=product["clothing_type"],
                department=product["department"],
                image_url=product["image_url"],
            )
            for position, product in enumerate(products)
        ]
    )


@router.post("/sessions/{session_id}/onboarding", response_model=OnboardingResult)
def submit_onboarding(
    session_id: str,
    body: OnboardingRequest,
    service: ServiceDep,
) -> OnboardingResult:
    service.submit_onboarding(session_id, tuple(body.product_ids))
    return OnboardingResult(onboarded=True)


@router.post(
    "/sessions/{session_id}/slates",
    response_model=SlateResponse,
)
def create_slate(
    session_id: str,
    service: ServiceDep,
    body: SlateRequest | None = None,
) -> SlateResponse:
    department = body.department if body else None
    view = service.create_slate(session_id, department)
    return _slate_response(service, view)


@router.post(
    "/sessions/{session_id}/slates/{recommendation_id}/ranking",
    response_model=RankingResponse,
)
def submit_ranking(
    session_id: str,
    recommendation_id: str,
    body: RankingRequest,
    service: ServiceDep,
) -> RankingResponse:
    result = service.submit_ranking(
        session_id,
        recommendation_id,
        tuple(body.ranked_product_ids),
    )
    return RankingResponse(
        state=result.state,
        no_change=result.no_change,
        round_count=result.round_count,
        stop_reason=result.stop_reason,
        duplicate=result.duplicate,
    )


@router.get("/sessions/{session_id}/picks", response_model=PicksResponse)
def get_picks(session_id: str, service: ServiceDep) -> PicksResponse:
    items = service.picks(session_id)
    return PicksResponse(
        items=[
            SlateItem(
                product_id=item["product_id"],
                position=position,
                title=item["title"],
                clothing_type=item["clothing_type"],
                department=item["department"],
                image_url=item["image_url"],
            )
            for position, item in enumerate(items)
        ]
    )


@router.post("/sessions/{session_id}/stop")
def stop_session(
    session_id: str,
    service: ServiceDep,
    body: StopRequest | None = None,
) -> dict[str, str]:
    service.stop(session_id, body.survey_score if body else None)
    return {"state": "stopped"}


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, service: ServiceDep) -> None:
    service.delete_session(session_id)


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
        return JSONResponse(
            status_code=409, content={"detail": str(exc), "code": exc.code}
        )

    @app.exception_handler(InvalidRankingError)
    async def _invalid(_: Request, exc: InvalidRankingError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(InvalidRequestError)
    async def _invalid_request(_: Request, exc: InvalidRequestError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})
