"""Settings for the recommender API. Separate from app/config.py, so no HF_TOKEN is needed."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class RecommenderSettings(BaseSettings):
    """Read ``CC_``-prefixed environment variables for the recommender service."""

    model_config = SettingsConfigDict(env_prefix="CC_", env_file=None, extra="ignore")

    catalog_dir: Path = Path("data/embeddings/embeddinggemma2_1k_v1")
    storage_dir: Path = Path("data/storage/recommender")
    image_dir: Path = Path("data/images")
    ui_dist_dir: Path = Path("frontend/dist")
    policy: str = "btucb"
    slate_size: int = 5
    candidate_pool_size: int = 100
    exploration: float = 1.0
    # Serving defaults are the benchmark-validated argmax (temperature 0, no exploration slice).
    temperature: float = 0.0
    exploration_rate: float = 0.0
    diversity_weight: float = 0.15
    preference_variant: str = "gradient"
    seed: int = 0
    cors_origins: list[str] = ["http://localhost:5173"]
