# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions correspond to the
`version` field in `pyproject.toml`. Each published Docker image (see `.github/workflows/ci.yml`)
is tagged with the version whose section is below, and that section becomes the GitHub
Release notes for the corresponding tag.

## [0.1.0] - 2026-09-08

### Added

- Size-chart extraction pipeline: downloads product listings from a Hugging Face dataset,
  runs PaddleOCR on each item's last/highest-res image, and uses an LLM (via litellm - Ollama,
  Gemini, OpenAI, etc.) to standardize the raw OCR text into a structured JSON size chart
  (`size`, `bust`, `waist`, `hip`, `shoulder`, `sleeve_length`, `length`, all in centimeters).
- Size labels are re-derived from the bust measurement against a standard reference table,
  correcting mislabeled or missing sizes in the source image.
- Product classification: uses the item's name to decide whether it's actually clothing with
  a real size chart, dropping non-clothing items (accessories, props, etc.) instead of
  hallucinating a chart for them; OCR text with no digits at all is rejected before ever
  reaching the LLM.
- `gender` field per item (`Men`, `Women`, `Boys`, `Girls`, `Toddler`, `Unisex`, `None`),
  inferred from product name/OCR wording, with a measurement-based fallback for toddler-range
  sizing.
- Batched processing that overlaps OCR (next batch) with LLM standardization (previous batch)
  on a background thread, with per-batch progress reporting.
- Incremental, mergeable output: results save to `results/` after every batch (not just at
  the end), merged by `parent_asin` across runs unless `--overwrite` is passed.
- FastAPI app (`GET /health`, `GET /sizes`) exposing the same pipeline over HTTP, plus a CLI
  entrypoint (`uv run main.py`).
- Dockerfile and `docker-compose.yml` for containerized deployment, defaulting to Qwen2.5 via
  Ollama as a free, structured-JSON-capable model.
- GitHub Actions CI: lint (`ruff`) + unit tests on every push/PR, plus a Docker build-validation
  job that only publishes to GHCR when a push to `main` bumps this file's version.
