"""Settings for the local recommender app. Separate from app/config.py, so no HF_TOKEN is needed."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    slate_size: int = 5
    candidate_pool_size: int = 100
    exploration: float = 1.0
    # First slate of a session is argmax; later slates sample at this temperature (D1).
    # Provisional value until the pre-registered sweep (plan C7/C8) sets it.
    # No exploration slice: exploration_rate stays 0.
    temperature: float = 1.0
    exploration_rate: float = 0.0
    diversity_weight: float = 0.15
    # Chosen by scripts/sweep_repeat_penalty.py (docs/results/repeat-penalty-sweep).
    repeat_penalty: float = Field(default=0.5, ge=0.0)
    max_showings: int = Field(default=2, ge=1)
    preference_variant: str = "gradient"
    seed: int = 0
    sim_enabled: bool = True
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]
