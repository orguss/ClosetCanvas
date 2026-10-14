# Closet Canvas

Closet Canvas is a recommendation system designed to help users choose outfits based on fashion trends, personal preferences, and fit. This system leverages computer vision models to analyze clothing items and provide personalized outfit suggestions.

This repo currently includes a **size-chart extraction pipeline**: it downloads product listings from a Hugging Face dataset, OCRs the size-chart image for each item with PaddleOCR, and uses an LLM (via [litellm](https://docs.litellm.ai/), so any provider works — Ollama, Gemini, OpenAI, etc.) to turn the raw OCR text into a clean, standardized JSON size chart.

## Project structure

```
app/
  config.py              # pydantic-settings Settings (dataset, models, embeddings, HF token)
  schemas.py              # SizeExtractionParams, shared by the API and the CLI
  jobs.py                  # JobManager: single-worker background job registry/runner
  main.py                # FastAPI app
  cli.py                 # Typer CLI entrypoint for running the pipeline from the terminal
  api/
    routes.py            # GET /health, POST /jobs/size-extraction, GET /jobs, GET /jobs/{id}[/results]
  services/
    ocr.py                # PaddleOCR wrapper: extract_text_from_image()
    dataset.py            # HF dataset download/load, size/embedding image selection, OCR
    embedding.py          # EmbeddingGemma image + metadata embedding client
    embedding_graph.py    # PCA image graph for stored embeddings
    size_standardizer.py  # LLM prompt + parsing that standardizes OCR text into a size chart
    pipeline.py            # batches OCR/LLM/EmbeddingGemma processing, appends output
tests/
  test_size_extractor.py
  test_size_standardizer.py
  test_pipeline.py
  test_jobs_api.py
main.py                  # root shim: ASGI app for `fastapi run main.py`, CLI when run directly
.env.example             # every documented env var, ready to copy to .env
Dockerfile
docker-compose.yml
```

## How the pipeline works

For each dataset item, in batches:

1. **OCR** (`app/services/dataset.py` + `app/services/ocr.py`) — grabs the item's last stored image (preferring its `hi_res`, then `large`, then `thumb` URL) and runs PaddleOCR on it to get raw text for size extraction.
2. **Standardize** (`app/services/size_standardizer.py`) — sends the raw OCR text to an LLM, which returns a fixed-shape JSON size chart (`size`, `bust`, `waist`, `hip`, `shoulder`, `sleeve_length`, `length`, all measurements normalized to centimeters). The size label itself is re-derived from the bust measurement against a project-defined table (loosely inspired by EN 13402-3's bust girth grouping, not a cited standard), so a mislabeled or missing size in the source image gets corrected. Items with no extractable size data are dropped.
3. **Embed + append** (`app/services/pipeline.py` and `app/services/embedding.py`) — adds an EmbeddingGemma vector using the second stored image when available, otherwise the first image, plus product metadata and standardized measurements. Each completed batch is appended to the output file as JSON-lines as soon as its embedding requests finish, rather than overwriting it, unless you explicitly ask for a clean start.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A Hugging Face token (`HF_TOKEN`) — required at startup even for the default public dataset
- An LLM to call via litellm — either:
  - [Ollama](https://ollama.com/) running locally (default model: `ollama/qwen2.5:7b`), or
  - An API key for a hosted provider (Gemini, OpenAI, etc.)

## Setup

```bash
uv sync
```

Copy `.env.example` to `.env` and fill in `HF_TOKEN` (required — see "Configuration reference" below for what each variable does):
Install the git hooks once so ruff runs on every commit:

```bash
uv run pre-commit install
```

Create a `.env` file in the repo root (loaded automatically):

```bash
cp .env.example .env
```

If you're using Ollama, make sure the model is pulled and the server is running:

```bash
ollama pull qwen2.5:7b
ollama serve
```

## Running the pipeline locally

### Via the CLI

```bash
uv run main.py --total 20 --batch-size 10
```

This downloads the dataset, processes items in batches of 10, and appends the result to `results/processed_sizes.jsonl` (one JSON object per line) — written incrementally as each batch finishes, not just at the end, so progress isn't lost. Common flags:

| Flag | Default | Description |
|---|---|---|
| `--total` | `20` | Total number of dataset items to process |
| `--batch-size` | `10` | Items per batch (OCR and LLM standardization overlap across batches) |
| `--repo-id` | `orguss/cc_data` | Hugging Face dataset repo id |
| `--filename` | `source/meta_Clothing_Shoes_and_Jewelry.parquet` | Dataset file within the repo |
| `--output` | `results/processed_sizes.jsonl` | Where to append the result (JSON-lines) |
| `--parser-model` | `$SIZE_PARSER_MODEL` or `ollama/qwen2.5:7b` | Any litellm model string, e.g. `ollama/qwen2.5:7b`, `gemini/gemini-1.5-flash`, `gpt-4o-mini` |
| `--overwrite` | off | Discard any existing `--output` file instead of appending to it |

Re-running the command appends new results onto the existing output file (no dedup by `parent_asin`), so you can build up the dataset incrementally across runs. Pass `--overwrite` to start clean.

### Embeddings

Embedding generation is part of the same pipeline run. After each batch has usable
standardized size data, `app/services/embedding.py` sends the first product image,
metadata, and all standardized measurements to the EmbeddingGemma `/embed` endpoint.
The returned record contains `embedding` and `embedding_dimensions`.

The default API is the public Hugging Face Space
[`misukisu/embeddinggemma-2-api`](https://huggingface.co/spaces/misukisu/embeddinggemma-2-api).
Override `EMBEDDING_API_URL`, `EMBEDDING_DIMENSIONS` (128, 256, 512, or 768), or
`EMBEDDING_TIMEOUT` in `.env` when using another compatible endpoint.

### Create an embedding image graph

After the pipeline has written `results/processed_sizes.jsonl`, create a readable
2D PCA visualization with product labels and category colors:

```bash
uv run python -m app.visualize \
  --input results/processed_sizes.jsonl \
  --output results/embedding-map.png
```

The graph uses the stored embedding vectors, not the source images. Nearby points
represent products with similar combined image, metadata, and size information.
Labels are limited to 100 by default to keep the image readable; change this with
`--max-labels 0` to hide labels or set another maximum. The output directory is
created automatically.

The normal pipeline CLI also creates `results/embedding-map.png` automatically after
successful embedding generation. Disable that automatic graph with
`--embedding-graph-output ""`, or choose another path with the same option.

The same graph can be created independently through the API after a pipeline run:

```bash
curl -X POST "http://localhost:8000/visualizations/embedding-graph" \
  -H "Content-Type: application/json" \
  -d '{"input_path":"results/processed_sizes.jsonl","output_path":"results/embedding-map.png","max_labels":100}' \
  --output results/embedding-map.png
```

This endpoint reads existing embeddings only; it does not rerun OCR, size
standardization, or EmbeddingGemma.

### Via the FastAPI server

```bash
uv run fastapi dev main.py
```

The pipeline runs as a background job, not inline in the request - a run can take minutes to hours, so the HTTP layer only queues it and lets you poll for status/results:

```bash
# Queue a run - returns immediately with a job id
curl -X POST "http://localhost:8000/jobs/size-extraction" \
  -H "Content-Type: application/json" \
  -d '{"total": 20, "batch_size": 10, "model": "ollama/qwen2.5:7b"}'
# => {"job_id": "...", "type": "size-extraction", "status": "queued", "progress": {"batch": 0, "total": 0}, "error": null}

# Poll status/progress
curl "http://localhost:8000/jobs/<job_id>"

# Once status is "done", fetch the results
curl "http://localhost:8000/jobs/<job_id>/results"

# List jobs (optionally filtered by type)
curl "http://localhost:8000/jobs?type=size-extraction"
```

Body/param fields for `POST /jobs/size-extraction` (all optional):

| Field | Default | Description |
|---|---|---|
| `total` | `20` | Total items to process |
| `batch_size` | `10` | Items per batch |
| `repo_id` | `orguss/cc_data` | Hugging Face dataset repo id |
| `filename` | `source/meta_Clothing_Shoes_and_Jewelry.parquet` | Dataset file within the repo |
| `model` | `ollama/qwen2.5:7b` | litellm model string |
| `embedding_dimensions` | `256` | EmbeddingGemma vector size |
| `embedding_timeout` | `60` | Image/API timeout in seconds |

Jobs run one at a time (a single background worker), which is also what makes sharing one PaddleOCR instance across requests safe. Job state is in-memory only and does not survive a server restart.

Other routes: `GET /` (health message), `GET /health`.

## Running with Docker

```bash
docker compose up --build
```

The container runs the complete OCR → standardization → embedding pipeline from
`app/services/pipeline.py` and mounts `./results` to `/app/results`. Run the full
pipeline from the host with:

```bash
docker compose run --rm closetcanvas \
  uv run --no-sync python main.py --total 20 \
  --output results/processed_sizes.jsonl --overwrite
```

The command above runs OCR, size standardization, and EmbeddingGemma generation in one
pipeline. Set `EMBEDDING_API_URL` in `.env` to point at a self-hosted compatible
`/embed` endpoint. The default is the public Hugging Face Space endpoint.

This builds the image and starts the API on `http://localhost:8000`, reading secrets/config from `.env`.

Recommended model for Docker/Ollama: **Qwen2.5** (`ollama/qwen2.5:7b`) — it's free/open-weight and noticeably more reliable at this structured-JSON size-chart task than smaller 3B models (which tend to hallucinate size charts for non-clothing items). `docker-compose.yml` defaults `SIZE_PARSER_MODEL` to it; pull it on the host first:

```bash
ollama pull qwen2.5:7b
```

Notes:
- **Ollama on the host**: `docker-compose.yml` sets `OLLAMA_API_BASE=http://host.docker.internal:11434` and adds the `host-gateway` mapping so a containerized app can reach an Ollama instance running on your machine. If you're using a hosted model instead (Gemini/OpenAI), just set the matching API key in `.env` and point `SIZE_PARSER_MODEL` at it — you can ignore the Ollama settings.
- **Model weights**: PaddleOCR downloads its model weights on first use into `~/.paddlex`. The compose file mounts a named volume (`paddlex-models`) at that path so weights persist across container restarts instead of re-downloading every time.
- **Dataset cache**: the downloaded HF dataset file is similarly persisted via the `hf-cache` volume (`~/.cache/huggingface`), so it isn't re-fetched on every container recreate. `HF_TOKEN` is still required at startup regardless — the app validates it's set before it does anything, whether or not the dataset needs fetching.
- **Podman**: Podman builds OCI-format images by default and silently ignores the Dockerfile's `HEALTHCHECK`. `docker-compose.yml` also declares an equivalent `healthcheck:` block so the health check still runs under Podman, not just Docker Buildx.

## Configuration reference

All of these can be set as environment variables (e.g. in `.env`) and are read by `app/config.py`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | _(required)_ | Hugging Face token; app fails to start if missing or empty |
| `DATASET_REPO_ID` | `orguss/cc_data` | Hugging Face dataset repo id |
| `DATASET_FILENAME` | `source/meta_Clothing_Shoes_and_Jewelry.parquet` | Dataset file within the repo |
| `PIPELINE_OUTPUT_PATH` | `results/processed_sizes.jsonl` | Default output path (CLI only) |
| `SIZE_PARSER_MODEL` | `ollama/qwen2.5:7b` | litellm model string used for size-chart standardization |
| `EMBEDDING_API_URL` | public EmbeddingGemma endpoint | Compatible `/embed` endpoint |
| `EMBEDDING_DIMENSIONS` | `256` | EmbeddingGemma vector size: 128, 256, 512, or 768 |
| `EMBEDDING_TIMEOUT` | `60` | Image download and embedding request timeout in seconds |

## Testing

```bash
uv run python -m pytest tests/ -q -m "not integration"
```

Drop the `-m "not integration"` filter to also run the one integration test, which performs a real OCR call against a sample image URL (no LLM/dataset network dependency beyond that). CI always excludes it, since it's slower and depends on an external image URL staying available.

## Commit messages

PR titles follow [Conventional Commits](https://www.conventionalcommits.org/)
(`feat: ...`, `fix: ...`, `ci: ...`); CI rejects a PR whose title does not. PRs are
squash-merged, so the title becomes the commit subject on `main`.

## CI

Every push and PR runs ruff (check + format) and pytest, then builds the Docker image.
Pushes to `main` publish it to `ghcr.io/orguss/closetcanvas` as `latest` and
`sha-<commit>`, so any run can be traced to the exact image that produced it.

## Versioning and CHANGELOG.md

Bumping `version` in `pyproject.toml` on `main` also tags the image with that version and
creates a GitHub Release. The release notes are that version's section of `CHANGELOG.md`,
and the publish fails if the section is missing. In the same PR as the bump: add the
section (`## [x.y.z] - YYYY-MM-DD`, newest first) and run `uv lock`, since `uv.lock`
records the project version and `uv sync --locked` fails when the two disagree.
