"""Request and response bodies of the simulator HTTP routes."""

from pydantic import BaseModel, Field, field_validator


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
