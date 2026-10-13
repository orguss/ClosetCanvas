"""Define validated request parameters shared by the API and CLI pipeline entry points."""

from typing import Literal

from pydantic import BaseModel, Field

from app.config import settings


class SizeExtractionParams(BaseModel):
    total: int = Field(
        default=settings.default_total_items,
        ge=1,
        le=500,
        description="Number of dataset items to process",
    )
    batch_size: int = Field(
        default=settings.default_batch_size,
        ge=1,
        le=100,
        description="Items per OCR/LLM batch",
    )
    repo_id: str = Field(
        default=settings.dataset_repo_id, description="Hugging Face dataset repo id"
    )
    filename: str = Field(
        default=settings.dataset_filename, description="Dataset file within the repo"
    )
    model: str = Field(
        default=settings.size_parser_model,
        description="litellm model string for size standardization",
    )
    embedding_dimensions: Literal[128, 256, 512, 768] = Field(
        default=settings.embedding_dimensions,
        description="EmbeddingGemma vector size",
    )
    embedding_timeout: float = Field(
        default=settings.embedding_timeout,
        gt=0,
        description="Timeout in seconds for image downloads and embedding requests",
    )
    embedding_graph_output: str | None = Field(
        default=None,
        description="Optional PNG path for a PCA graph after embeddings are generated",
    )
    embedding_graph_max_labels: int = Field(
        default=100,
        ge=0,
        description="Maximum product labels to draw on the embedding graph",
    )


class EmbeddingGraphParams(BaseModel):
    input_path: str = Field(
        default="results/processed_sizes.jsonl",
        description="JSONL file containing completed embeddings",
    )
    output_path: str = Field(
        default="results/embedding-map.png",
        description="PNG path to create",
    )
    max_labels: int = Field(
        default=100,
        ge=0,
        description="Maximum product labels to draw",
    )
