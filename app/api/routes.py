from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from app.config import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_REPO_ID,
    DEFAULT_SIZE_MODEL,
    HF_TOKEN,
)
from app.services.pipeline import run_pipeline

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "chilling"}


@router.get("/sizes")
async def get_sizes(
    total: int = 20,
    batch_size: int = 10,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_DATASET_FILENAME,
    model: str = DEFAULT_SIZE_MODEL,
):
    """Run the OCR + size-standardization pipeline over `total` dataset items
    (processed in batches of `batch_size`) and return the result as JSON.
    """
    results = await run_in_threadpool(
        run_pipeline,
        total_items=total,
        batch_size=batch_size,
        repo_id=repo_id,
        filename=filename,
        token=HF_TOKEN,
        parser_model=model,
    )
    return results
