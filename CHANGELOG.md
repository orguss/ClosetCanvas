# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions match the `version`
field in `pyproject.toml`. Bumping that version on `main` publishes a Docker image tagged with
it and creates a GitHub Release whose notes are that version's section below.

## [Unreleased]

### Added

- Size-chart extraction pipeline: downloads product listings from a Hugging Face dataset,
  runs PaddleOCR on each item's last/highest-res image, and uses an LLM (via litellm - Ollama,
  Gemini, OpenAI, etc.) to standardize the raw OCR text into a structured JSON size chart
  (`size`, `bust`, `waist`, `hip`, `shoulder`, `sleeve_length`, `length`, all in centimeters).
- Size labels are re-derived from the bust measurement against a project-defined table
  (loosely inspired by EN 13402-3's bust girth grouping, not a cited standard), correcting
  mislabeled or missing sizes in the source image.
- Product classification: uses the item's name to decide whether it's actually clothing with
  a real size chart, dropping non-clothing items (accessories, props, etc.) instead of
  hallucinating a chart for them; OCR text with no digits at all is rejected before ever
  reaching the LLM.
- `gender` field per item (`Men`, `Women`, `Boys`, `Girls`, `Toddler`, `Unisex`, `None`),
  inferred from product name/OCR wording, with a measurement-based fallback for toddler-range
  sizing.
- Batched processing that overlaps OCR (next batch) with LLM standardization (previous batch)
  on a background thread, with per-batch progress reporting.
- Incremental output: each batch's results are appended to `results/` (as JSON-lines) as
  soon as that batch finishes, not just at the very end; `--overwrite` starts clean instead
  of appending onto a prior run's file (results across runs are not deduplicated or merged).
- FastAPI app exposing the pipeline as a background job over HTTP: `POST /jobs/size-extraction`
  to queue a run, `GET /jobs/{job_id}` to poll status/progress, `GET /jobs/{job_id}/results`
  once done, `GET /jobs` to list jobs, and `GET /health`; plus a CLI entrypoint (`uv run main.py`).
- `HF_TOKEN` is required and validated at startup (non-empty), rather than failing deep inside
  the Hugging Face client; OCR engine initialization failures (e.g. a broken native dependency)
  now fail the job instead of silently producing empty results for every item.
- Dockerfile and `docker-compose.yml` for containerized deployment, defaulting to Qwen2.5 via
  Ollama as a free, structured-JSON-capable model.
- Ruff lint and format configuration (line length 88) with a pre-commit config that runs it.
- GitHub Actions CI: ruff check/format and pytest on every push and PR, and a Docker image
  build on every PR. Pushes to `main` publish the image to GHCR as `latest` and
  `sha-<commit>`; bumping the version adds a version tag and a GitHub Release.
- PR titles are validated against Conventional Commits.
- Tests covering the dataset/OCR helpers, size standardization, the job/pipeline batching
  logic, and the jobs API.

## [0.1.0] - 2026-09-08

### Added

- FastAPI app with `GET /health`, a Dockerfile, and the dataset converter script.
