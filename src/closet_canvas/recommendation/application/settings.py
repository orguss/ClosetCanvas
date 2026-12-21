"""Settings of the web app (CC_ prefix). Sizing has its own, which need HF_TOKEN."""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from closet_canvas.recommendation.domain.arms import ARM_MODES, DISPLAY_ORDER_MODES
from closet_canvas.recommendation.domain.config import PREFERENCE_VARIANTS, PolicyConfig


class RecommenderSettings(BaseSettings):
    """Read ``CC_``-prefixed environment variables for the recommender service."""

    model_config = SettingsConfigDict(env_prefix="CC_", env_file=None, extra="ignore")

    catalog_dir: Path = Path("data/embeddings/embeddinggemma2_1k_v1")
    image_dir: Path = Path("data/images")
    ui_dist_dir: Path = Path("frontend/dist")
    # Session data lives here and is deleted on Stop and at server start and stop.
    session_dir: Path = Path("data/local/sessions")
    # Anonymized pilot log. Append-only, never deleted by the app.
    evaluation_dir: Path = Path("data/local/evaluation")
    policy: str = "btucb"
    # "learned": every session gets the learned policy. "ab": 50/50 learned vs random.
    arm_mode: str = "learned"
    # "model": show rank order. "random": show a seeded shuffle. "ab": 50/50 per session.
    display_order: str = "model"
    slate_size: int = 5
    candidate_pool_size: int = 100
    exploration: float = 1.0
    # First slate of a session is argmax; later slates sample at this temperature (D1).
    # Set by the pre-registered S0 sweep (docs/results/temperature-sweep/summary.json):
    # largest grid value within tolerance with retention not lower. This is the grid edge (2.0 of 0..2).
    # No exploration slice: exploration_rate stays 0.
    temperature: float = Field(default=2.0, ge=0.0)
    exploration_rate: float = 0.0
    diversity_weight: float = 0.15
    # Chosen by scripts/sweep_repeat_penalty.py (docs/results/repeat-penalty-sweep).
    repeat_penalty: float = Field(default=0.5, ge=0.0)
    max_showings: int = Field(default=2, ge=1)
    preference_variant: str = "gradient"
    seed: int = 0
    sim_enabled: bool = True
    # Size-extraction job routes. Off by default, since they need HF_TOKEN.
    sizing_enabled: bool = False
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]

    # Checked at startup against the values the recommender accepts, so a typo
    # stops the server instead of failing the first session.
    @field_validator("policy")
    @classmethod
    def _known_policy(cls, value: str) -> str:
        PolicyConfig(name=value)
        return value

    @field_validator("arm_mode")
    @classmethod
    def _known_arm_mode(cls, value: str) -> str:
        return _one_of(value, ARM_MODES, "arm_mode")

    @field_validator("display_order")
    @classmethod
    def _known_display_order(cls, value: str) -> str:
        return _one_of(value, DISPLAY_ORDER_MODES, "display_order")

    @field_validator("preference_variant")
    @classmethod
    def _known_preference_variant(cls, value: str) -> str:
        return _one_of(value, PREFERENCE_VARIANTS, "preference_variant")


def _one_of(value: str, allowed: frozenset[str], name: str) -> str:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}; got {value!r}.")
    return value
