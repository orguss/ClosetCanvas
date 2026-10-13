"""Load environment-backed settings and publish pipeline configuration defaults."""

import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# APP_ENV_FILE="" turns off .env loading; tests/conftest.py sets it.
_ENV_FILE = os.getenv("APP_ENV_FILE", ".env") or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore")

    hf_token: str = Field(min_length=1, alias="HF_TOKEN")
    dataset_repo_id: str = Field(default="orguss/cc_data", alias="DATASET_REPO_ID")
    dataset_filename: str = Field(
        default="source/meta_Clothing_Shoes_and_Jewelry.parquet",
        alias="DATASET_FILENAME",
    )
    pipeline_output_path: str = Field(
        default="results/processed_sizes.jsonl", alias="PIPELINE_OUTPUT_PATH"
    )
    size_parser_model: str = Field(
        default="ollama/qwen2.5:7b", alias="SIZE_PARSER_MODEL"
    )
    embedding_api_url: str = Field(
        default="https://misukisu-embeddinggemma-2-api.hf.space/embed",
        alias="EMBEDDING_API_URL",
    )
    embedding_dimensions: int = Field(default=256, ge=128, alias="EMBEDDING_DIMENSIONS")
    embedding_timeout: float = Field(default=60, gt=0, alias="EMBEDDING_TIMEOUT")

    default_total_items: int = Field(default=20, ge=1)
    default_batch_size: int = Field(default=10, ge=1)


settings = Settings()

HF_TOKEN = settings.hf_token
DEFAULT_REPO_ID = settings.dataset_repo_id
DEFAULT_DATASET_FILENAME = settings.dataset_filename
DEFAULT_OUTPUT_PATH = settings.pipeline_output_path
DEFAULT_SIZE_MODEL = settings.size_parser_model
DEFAULT_EMBEDDING_API_URL = settings.embedding_api_url
DEFAULT_EMBEDDING_DIMENSIONS = settings.embedding_dimensions
DEFAULT_EMBEDDING_TIMEOUT = settings.embedding_timeout
