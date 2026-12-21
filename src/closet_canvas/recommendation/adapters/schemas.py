"""Pydantic request and response models for the recommender API."""

from pydantic import BaseModel, Field, field_validator


class ConfigResponse(BaseModel):
    sim_enabled: bool
    slate_size: int
    round_cap: int
    no_change_to_settle: int


class SessionCreated(BaseModel):
    session_id: str
    state: str
    round_count: int


class SessionCreateRequest(BaseModel):
    department: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Men or Women. Omit or null for no department filter.",
    )
    onboard: bool = Field(
        default=False,
        description="Ask the user to pick 3 of a 9-product template before the first slate.",
    )


class SlateRequest(BaseModel):
    department: str | None = Field(default=None, min_length=1, max_length=64)


class SlateItem(BaseModel):
    product_id: str
    position: int = Field(ge=0, description="Display position (0-based)")
    title: str | None
    clothing_type: str | None
    department: str | None
    image_url: str | None


class SlateResponse(BaseModel):
    recommendation_id: str
    round: int = Field(ge=1, description="1-based round within the session")
    items: list[SlateItem]


class RankingRequest(BaseModel):
    ranked_product_ids: list[str] = Field(min_length=2, max_length=50)


class RankingResponse(BaseModel):
    state: str
    no_change: bool
    round_count: int
    stop_reason: str | None
    duplicate: bool


class SessionStatus(BaseModel):
    session_id: str
    state: str
    round_count: int
    consecutive_no_change: int
    stop_reason: str | None
    pending_slate: SlateResponse | None
    department: str | None = None
    onboarding_required: bool = False


class OnboardingResponse(BaseModel):
    items: list[SlateItem]


class OnboardingRequest(BaseModel):
    product_ids: list[str] = Field(min_length=3, max_length=3)


class OnboardingResult(BaseModel):
    onboarded: bool


class PicksResponse(BaseModel):
    items: list[SlateItem]


class StopRequest(BaseModel):
    survey_score: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="How well the picks match taste, 1 to 5. Omit to skip.",
    )


class ProductResponse(BaseModel):
    product_id: str
    title: str | None
    clothing_type: str | None
    department: str | None
    image_url: str | None


class SimRunRequest(BaseModel):
    personas: list[str] = Field(min_length=1, max_length=5)
    policies: list[str] = Field(min_length=1, max_length=3)
    users: int = Field(
        default=10,
        ge=2,
        le=200,
        description="Users per persona per seed; at least 2 so the interval is defined",
    )
    rounds: int = Field(default=10, ge=1, le=200)
    seed: int = Field(default=0, ge=0)

    @field_validator("personas", "policies")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("entries must be unique")
        return value


class SimRunCreated(BaseModel):
    run_id: str
    status: str
    total_units: int


class SimRunStatus(BaseModel):
    run_id: str
    status: str
    completed_units: int
    total_units: int
    error: str | None
