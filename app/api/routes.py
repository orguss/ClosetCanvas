"""Provide health and job endpoints that submit and expose pipeline work."""

from fastapi import APIRouter, HTTPException

from app.config import HF_TOKEN
from app.jobs import Job, job_manager
from app.schemas import SizeExtractionParams
from app.services.pipeline import run_pipeline

router = APIRouter()

SIZE_EXTRACTION_JOB_TYPE = "size-extraction"


def _run_size_extraction(job: Job) -> list:
    params = SizeExtractionParams(**job.params)

    def on_progress(batch: int, total: int) -> None:
        job.progress = {"batch": batch, "total": total}

    return run_pipeline(
        total_items=params.total,
        batch_size=params.batch_size,
        repo_id=params.repo_id,
        filename=params.filename,
        output=None,
        token=HF_TOKEN,
        parser_model=params.model,
        embedding_dimensions=params.embedding_dimensions,
        embedding_timeout=params.embedding_timeout,
        progress_callback=on_progress,
    )


job_manager.register(SIZE_EXTRACTION_JOB_TYPE, _run_size_extraction)


def _job_view(job: Job) -> dict:
    return {
        "job_id": job.id,
        "type": job.type,
        "status": job.status,
        "progress": job.progress,
        "error": job.error,
    }


@router.get("/health")
async def health():
    return {"status": "chilling"}


@router.post("/jobs/size-extraction")
async def create_size_extraction_job(params: SizeExtractionParams):
    """Queue a size-extraction run and return immediately; poll GET /jobs/{job_id} for
    status/progress and GET /jobs/{job_id}/results once it's done.
    """
    job = job_manager.submit(SIZE_EXTRACTION_JOB_TYPE, params.model_dump())
    return _job_view(job)


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_view(job)


@router.get("/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done":
        raise HTTPException(status_code=409, detail=f"Job is {job.status}, not done")
    return job.results


@router.get("/jobs")
async def list_jobs(type: str | None = None):
    return [_job_view(job) for job in job_manager.list(job_type=type)]
