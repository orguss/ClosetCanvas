"""The limits on a size-extraction run's parameters."""

from pydantic import BaseModel, Field

from closet_pipeline.sizing.application.settings import settings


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
