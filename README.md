# Closet Canvas

Closet Canvas is a recommendation system designed to help users choose outfits based on fashion trends, personal preferences, and fit. This system leverages computer vision models to analyze clothing items and provide personalized outfit suggestions.

This repo currently includes a **size-chart extraction pipeline**: it downloads product listings from a Hugging Face dataset, OCRs the size-chart image for each item with PaddleOCR, and uses an LLM (via [litellm](https://docs.litellm.ai/), so any provider works — Ollama, Gemini, OpenAI, etc.) to turn the raw OCR text into a clean, standardized JSON size chart.

## Project structure

```
app/
  config.py              # env-driven settings (dataset repo/file, default model, HF token)
  main.py                # FastAPI app
  cli.py                 # CLI entrypoint for running the pipeline from the terminal
  api/
    routes.py            # GET /health, GET /sizes
  services/
    ocr.py                # PaddleOCR wrapper: extract_text_from_image()
    dataset.py            # HF dataset download/load, last-image-url lookup, per-item OCR
    size_standardizer.py  # LLM prompt + parsing that standardizes OCR text into a size chart
    pipeline.py            # batches items, overlaps OCR with LLM calls, merges/writes output
scripts/
  dataset_converter.py   # one-off utility: JSONL -> CSV/JSON
tests/
  test_size_extractor.py
main.py                  # root shim: ASGI app for `fastapi run main.py`, CLI when run directly
Dockerfile
docker-compose.yml
```

## How the pipeline works

For each dataset item, in batches:

1. **OCR** (`app/services/dataset.py` + `app/services/ocr.py`) — grabs the item's last/highest-res image and runs PaddleOCR on it to get raw text.
2. **Standardize** (`app/services/size_standardizer.py`) — sends the raw OCR text to an LLM, which returns a fixed-shape JSON size chart (`size`, `bust`, `waist`, `hip`, `shoulder`, `sleeve_length`, `length`, all measurements normalized to centimeters). The size label itself is re-derived from the bust measurement against a standard reference table, so a mislabeled or missing size in the source image gets corrected. Items with no extractable size data are dropped.
3. **Batch + merge** (`app/services/pipeline.py`) — processes items in configurable batch sizes; while one batch is being standardized by the LLM (slow), the next batch's OCR (also slow) runs concurrently. Results are merged into any existing output file by `parent_asin` instead of overwriting it, unless you explicitly ask for a clean start.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A Hugging Face token (`HF_TOKEN`) if the dataset file isn't already cached locally
- An LLM to call via litellm — either:
  - [Ollama](https://ollama.com/) running locally (default model: `ollama/llama3.2:3b`), or
  - An API key for a hosted provider (Gemini, OpenAI, etc.)

## Setup

```bash
uv sync
```

Create a `.env` file in the repo root (loaded automatically):

```bash
HF_TOKEN=hf_...

# Optional overrides — see "Configuration" below for defaults
DATASET_REPO_ID=orguss/cc_data
DATASET_FILENAME=cc_sample_data.json
SIZE_PARSER_MODEL=ollama/llama3.2:3b
```

If you're using Ollama, make sure the model is pulled and the server is running:

```bash
ollama pull llama3.2:3b
ollama serve
```

## Running the pipeline locally

### Via the CLI

```bash
uv run main.py --total 20 --batch-size 10
```

This downloads the dataset, processes items in batches of 10, and saves the combined result to `results/processed_sizes.json` — written incrementally as each batch finishes, not just at the end, so progress isn't lost. Common flags:

| Flag | Default | Description |
|---|---|---|
| `--total` | `20` | Total number of dataset items to process |
| `--batch-size` | `10` | Items per batch (OCR and LLM standardization overlap across batches) |
| `--repo-id` | `orguss/cc_data` | Hugging Face dataset repo id |
| `--filename` | `cc_sample_data.json` | Dataset file within the repo |
| `--output` | `results/processed_sizes.json` | Where to write the result |
| `--token` | `$HF_TOKEN` | Hugging Face token, if needed |
| `--parser-model` | `$SIZE_PARSER_MODEL` or `ollama/llama3.2:3b` | Any litellm model string, e.g. `ollama/qwen2.5:7b`, `gemini/gemini-1.5-flash`, `gpt-4o-mini` |
| `--overwrite` | off | Discard any existing `--output` file instead of merging into it |

Re-running the command with a larger `--total` (or a different batch) merges new results into the existing output file by `parent_asin`, so you can build up the dataset incrementally. Pass `--overwrite` to start clean.

### Via the FastAPI server

```bash
uv run fastapi dev main.py
```

Then hit the pipeline as an HTTP endpoint and get JSON back directly (no file write):

```bash
curl "http://localhost:8000/sizes?total=20&batch_size=10&model=ollama/llama3.2:3b"
```

| Query param | Default | Description |
|---|---|---|
| `total` | `20` | Total items to process |
| `batch_size` | `10` | Items per batch |
| `repo_id` | `orguss/cc_data` | Hugging Face dataset repo id |
| `filename` | `cc_sample_data.json` | Dataset file within the repo |
| `model` | `ollama/llama3.2:3b` | litellm model string |

Other routes: `GET /` (health message), `GET /health`.

## Running with Docker

```bash
docker compose up --build
```

This builds the image and starts the API on `http://localhost:8000`, reading secrets/config from `.env`.

Recommended model for Docker/Ollama: **Qwen2.5** (`ollama/qwen2.5:7b`) — it's free/open-weight and noticeably more reliable at this structured-JSON size-chart task than smaller 3B models (which tend to hallucinate size charts for non-clothing items). `docker-compose.yml` defaults `SIZE_PARSER_MODEL` to it; pull it on the host first:

```bash
ollama pull qwen2.5:7b
```

Notes:
- **Ollama on the host**: `docker-compose.yml` sets `OLLAMA_API_BASE=http://host.docker.internal:11434` and adds the `host-gateway` mapping so a containerized app can reach an Ollama instance running on your machine. If you're using a hosted model instead (Gemini/OpenAI), just set the matching API key in `.env` and point `SIZE_PARSER_MODEL` at it — you can ignore the Ollama settings.
- **Model weights**: PaddleOCR downloads its model weights on first use into `~/.paddlex`. The compose file mounts a named volume (`paddlex-models`) at that path so weights persist across container restarts instead of re-downloading every time.

## Configuration reference

All of these can be set as environment variables (e.g. in `.env`) and are read by `app/config.py`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | _(none)_ | Hugging Face token, used to download the dataset file if not already local |
| `DATASET_REPO_ID` | `orguss/cc_data` | Hugging Face dataset repo id |
| `DATASET_FILENAME` | `cc_sample_data.json` | Dataset file within the repo |
| `PIPELINE_OUTPUT_PATH` | `results/processed_sizes.json` | Default output path (CLI only) |
| `SIZE_PARSER_MODEL` | `ollama/llama3.2:3b` | litellm model string used for size-chart standardization |

## Testing

```bash
uv run python -m pytest tests/ -q -m "not integration"
```

Drop the `-m "not integration"` filter to also run the one integration test, which performs a real OCR call against a sample image URL (no LLM/dataset network dependency beyond that). CI always excludes it, since it's slower and depends on an external image URL staying available.

## CI

`.github/workflows/ci.yml` runs on every push/PR:

- **lint** — `ruff check` + `ruff format --check`
- **test** — the unit test suite (integration test excluded)
- **docker** — after lint/test pass, always builds the Docker image to make sure the `Dockerfile` still works. It's only **published** to `ghcr.io/<owner>/<repo>` (tagged `latest` and the `pyproject.toml` version) when both are true: the push landed on `main`, and that push bumped the `version` field in `pyproject.toml`. Merging unrelated changes to `main` builds but never publishes a new image — bump the version to cut a new one.
  When it does publish, CI also reads that version's section out of `CHANGELOG.md` and creates a GitHub Release (tag `v<version>`) with that section as the release notes — so every published image has a matching, human-readable changelog. If `CHANGELOG.md` has no `## [<version>]` section for the version you bumped to, the job fails with a clear error instead of publishing.

## Versioning & CHANGELOG.md

Bump `version` in `pyproject.toml` and add a matching `## [<version>] - <date>` section to the top of `CHANGELOG.md` (newest first, [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) style) whenever you want to cut a new published Docker image + GitHub Release. Both steps are required — CI checks for the changelog section before publishing.
