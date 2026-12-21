"""Define validated request parameters shared by the API and CLI pipeline entry points."""

from pydantic import BaseModel, ConfigDict, Field

from closet_canvas.sizing.application.settings import settings


class SizeExtractionParams(BaseModel):
    """Caller-controlled parameters of a size-extraction run.

    The dataset and the model come from server settings, so an API caller cannot spend
    the server's tokens on another repo or provider. Any other field is rejected.
    """

    model_config = ConfigDict(extra="forbid")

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
