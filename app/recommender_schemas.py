"""Pydantic request and response models for the recommender API."""

from pydantic import BaseModel, Field, field_validator


class UserCreated(BaseModel):
    user_id: str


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
    round: int = Field(ge=1, description="1-based round for this user")
    items: list[SlateItem]


class RankingRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    ranked_product_ids: list[str] = Field(min_length=2, max_length=50)
    next_slate: bool = False
    department: str | None = Field(default=None, min_length=1, max_length=64)


class RankingResponse(BaseModel):
    round_count: int
    duplicate: bool
    next_slate: SlateResponse | None = None


class UserDiagnostics(BaseModel):
    preference_norm: float
    updated_at: str | None


class UserSummary(BaseModel):
    user_id: str
    round_count: int
    diagnostics: UserDiagnostics


class HistoryRound(BaseModel):
    recommendation_id: str
    displayed_product_ids: list[str]
    ranked_product_ids: list[str] | None


class HistoryResponse(BaseModel):
    user_id: str
    rounds: list[HistoryRound]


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
