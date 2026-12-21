"""Load environment-backed settings and publish pipeline configuration defaults."""

import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# APP_ENV_FILE="" turns off .env loading; tests/conftest.py sets it.
_ENV_FILE = os.getenv("APP_ENV_FILE", ".env") or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore")

    # Read by size extraction alone, through require_hf_token(), so every other command
    # and the recommender start without it.
    hf_token: str = Field(default="", alias="HF_TOKEN")
    dataset_repo_id: str = Field(default="orguss/cc_data", alias="DATASET_REPO_ID")
    dataset_filename: str = Field(
        default="cc_sample_data.json", alias="DATASET_FILENAME"
    )
    pipeline_output_path: str = Field(
        default="results/processed_sizes.jsonl", alias="PIPELINE_OUTPUT_PATH"
    )
    size_parser_model: str = Field(
        default="ollama/qwen2.5:7b", alias="SIZE_PARSER_MODEL"
    )

    default_total_items: int = Field(default=20, ge=1)
    default_batch_size: int = Field(default=10, ge=1)
    # Finished API jobs kept in memory; older finished jobs are dropped.
    max_finished_jobs: int = Field(default=50, ge=1, alias="MAX_FINISHED_JOBS")


settings = Settings()

DEFAULT_REPO_ID = settings.dataset_repo_id
DEFAULT_DATASET_FILENAME = settings.dataset_filename
DEFAULT_OUTPUT_PATH = settings.pipeline_output_path
DEFAULT_SIZE_MODEL = settings.size_parser_model


def require_hf_token() -> str:
    """Return HF_TOKEN, which size extraction needs to download its dataset."""
    if not settings.hf_token:
        raise RuntimeError("HF_TOKEN is not set; size extraction needs it.")
    return settings.hf_token
