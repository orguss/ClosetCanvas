# Closet Canvas

Closet Canvas is a personalized garment recommender. It learns a user's preferences from their rankings of five-product slates and updates the next slate after each round.

This repo includes a **size-chart extraction pipeline** (`app/`) and an **RL garment recommender** (`src/closet_canvas/rl_recommender/`). The size-chart pipeline downloads product listings from a Hugging Face dataset, OCRs the size-chart image for each item with PaddleOCR, and uses an LLM (via [litellm](https://docs.litellm.ai/), so any provider works — Ollama, Gemini, OpenAI, etc.) to turn the raw OCR text into a clean, standardized JSON size chart.

## Project structure

```
app/
  config.py              # pydantic-settings Settings (dataset repo/file, default model, HF token)
  schemas.py              # SizeExtractionParams, shared by the API and the CLI
  jobs.py                  # JobManager: single-worker background job registry/runner
  main.py                # FastAPI app
  cli.py                 # Typer CLI entrypoint for running the pipeline from the terminal
  api/
    routes.py            # GET /health, POST /jobs/size-extraction, GET /jobs, GET /jobs/{id}[/results]
  services/
    ocr.py                # PaddleOCR wrapper: extract_text_from_image()
    dataset.py            # HF dataset download/load, last-image-url lookup, per-item OCR
    size_standardizer.py  # LLM prompt + parsing that standardizes OCR text into a size chart
    pipeline.py            # batches items, overlaps OCR with LLM calls, appends output
src/
  closet_canvas/
    rl_recommender/      # catalog, preference estimation, feedback, policies, slate, storage, eval
    sim/                 # synthetic users, harness, benchmark runner, statistics, off-policy checks
app/                     # recommender API (FastAPI) and the size-chart API (see below)
  recommender_main.py    # FastAPI entrypoint for the recommender (serves the built UI)
  recommender_settings.py # CC_-prefixed settings (catalog, storage, policy)
  recommender_schemas.py  # request/response models
  api/                   # recommender_routes.py, sim_routes.py
  services/              # recommender_service.py, sim_runs.py
frontend/               # Vite + React UI: Play (rank slates) and Simulator pages
docs/
  rl_recommender_design.md
  adr/                  # architecture decision records
  benchmark-protocol.md # pre-registered benchmark hypotheses and design
scripts/
  source_data/           # raw data conversion and inventory scripts
  raw_data/              # raw metadata and review filtering/inspection scripts
  processed_data/        # processed metadata and review creation scripts
  extract_size_chart_images.py
tests/
  test_size_extractor.py
  test_size_standardizer.py
  test_pipeline.py
  test_jobs_api.py
  test_extract_size_chart_images.py
  rl_recommender/        # unit tests for rl_recommender
main.py                  # root shim: ASGI app for `fastapi run main.py`, CLI when run directly
.env.example             # every documented env var, ready to copy to .env
Dockerfile
docker-compose.yml
```

## How the pipeline works

For each dataset item, in batches:

1. **OCR** (`app/services/dataset.py` + `app/services/ocr.py`) — grabs the item's last/highest-res image and runs PaddleOCR on it to get raw text.
2. **Standardize** (`app/services/size_standardizer.py`) — sends the raw OCR text to an LLM, which returns a fixed-shape JSON size chart (`size`, `bust`, `waist`, `hip`, `shoulder`, `sleeve_length`, `length`, all measurements normalized to centimeters). The size label itself is re-derived from the bust measurement against a project-defined table (loosely inspired by EN 13402-3's bust girth grouping, not a cited standard), so a mislabeled or missing size in the source image gets corrected. Items with no extractable size data are dropped.
3. **Batch + append** (`app/services/pipeline.py`) — processes items in configurable batch sizes; while one batch is being standardized by the LLM (slow), the next batch's OCR (also slow) runs concurrently. Each batch's results are appended to the output file as JSON-lines as soon as they're ready, rather than overwriting it, unless you explicitly ask for a clean start.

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

Install the git hooks once so ruff runs on every commit:

```bash
uv run pre-commit install
```

Copy `.env.example` to `.env` in the repo root (loaded automatically) and fill in `HF_TOKEN` (required — see "Configuration reference" below for what each variable does):

```bash
cp .env.example .env
```

If you're using Ollama, make sure the model is pulled and the server is running:

```bash
ollama pull qwen2.5:7b
ollama serve
```

## Extract size-chart images

`scripts/extract_size_chart_images.py` finds the size-chart image(s) of each item with
PaddleOCR only: every image is OCR'd, and one whose text looks like a clothing
measurement table (several measurement words, many numbers, no shoe/jewelry/watch
words) is saved as `<out>/size_charts/<parent_asin>_<position>.jpg`.

```bash
uv run python -m scripts.extract_size_chart_images --out data/size_charts --start 0 --limit 500
```

### Choosing the strictness

An image counts as a chart when its OCR text has at least `--min-sizes` distinct size
labels (S, M, L, XL, ...), `--min-measures` measurement words (bust, waist, cm, ...) and
`--min-numbers` numbers, and doesn't mention shoes, feet, rings, watches or similar
(unless `--include-non-clothing`). Pick a preset, then override any single threshold:

| Preset | sizes | measures | numbers | Effect |
|---|---|---|---|---|
| `loose` (default) | 0 | 3 | 12 | More images; also keeps numeric and age-based tables, with more borderline ones |
| `strict` | 3 | 3 | 12 | Fewer, cleaner images; misses tables without S/M/L labels |

```bash
# stricter than the preset: require 5 size labels and 20 numbers
uv run python -m scripts.extract_size_chart_images --preset strict --min-sizes 5 --min-numbers 20
```

Raising a number makes it stricter (fewer images, fewer false positives); lowering it is
looser. These presets are heuristics; they haven't been validated against human labels,
so spot-check the first batch.

**Changing your mind later.** Every image's OCR text and counts (`sizes`, `measures`,
`numbers`) are stored in `results.csv`, so you can re-apply a different strictness
without re-running OCR. Pass the new settings with `--reclassify`:

```bash
uv run python -m scripts.extract_size_chart_images --preset strict --reclassify
```

Images that no longer pass are moved to `<out>/rejected/`, and newly accepted ones are
downloaded into `size_charts/`. Use the same strictness flags on later runs against the
same `--out`, or `size_charts/` will mix rules.

`results.csv` records every processed image with its OCR text (the run resumes from it),
and `charts.csv` lists only the charts. Paddle can segfault on some images; the script
skips a crashing image on the next run, so wrap long runs in a retry loop.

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
| `--filename` | `cc_sample_data.json` | Dataset file within the repo |
| `--output` | `results/processed_sizes.jsonl` | Where to append the result (JSON-lines) |
| `--parser-model` | `$SIZE_PARSER_MODEL` or `ollama/qwen2.5:7b` | Any litellm model string, e.g. `ollama/qwen2.5:7b`, `gemini/gemini-1.5-flash`, `gpt-4o-mini` |
| `--overwrite` | off | Discard any existing `--output` file instead of appending to it |

Re-running the command appends new results onto the existing output file (no dedup by `parent_asin`), so you can build up the dataset incrementally across runs. Pass `--overwrite` to start clean.

### Via the FastAPI server

```bash
uv run fastapi dev main.py
```

The pipeline runs as a background job, not inline in the request - a run can take minutes to hours, so the HTTP layer only queues it and lets you poll for status/results:

```bash
# Queue a run - returns immediately with a job id
curl -X POST "http://localhost:8000/jobs/size-extraction" \
  -H "Content-Type: application/json" \
  -d '{"total": 20, "batch_size": 10}'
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

The dataset and the model come from the server's settings (`DATASET_REPO_ID`, `DATASET_FILENAME`, `SIZE_PARSER_MODEL`), so a caller cannot point the server's tokens at another repo or provider. A request with any other field is rejected with 422.

Jobs run one at a time (a single background worker), which is also what makes sharing one PaddleOCR instance across requests safe. Job state is in-memory only and does not survive a server restart. The server keeps the last `MAX_FINISHED_JOBS` finished jobs; an older one returns 404.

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
- **Dataset cache**: the downloaded HF dataset file is similarly persisted via the `hf-cache` volume (`~/.cache/huggingface`), so it isn't re-fetched on every container recreate. `HF_TOKEN` is still required at startup regardless — the app validates it's set before it does anything, whether or not the dataset needs fetching.
- **Podman**: Podman builds OCI-format images by default and silently ignores the Dockerfile's `HEALTHCHECK`. `docker-compose.yml` also declares an equivalent `healthcheck:` block so the health check still runs under Podman, not just Docker Buildx.

## Configuration reference

All of these can be set as environment variables (e.g. in `.env`) and are read by `app/config.py`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | _(required)_ | Hugging Face token; app fails to start if missing or empty |
| `DATASET_REPO_ID` | `orguss/cc_data` | Hugging Face dataset repo id |
| `DATASET_FILENAME` | `cc_sample_data.json` | Dataset file within the repo |
| `PIPELINE_OUTPUT_PATH` | `results/processed_sizes.jsonl` | Default output path (CLI only) |
| `SIZE_PARSER_MODEL` | `ollama/qwen2.5:7b` | litellm model string used for size-chart standardization |
| `MAX_FINISHED_JOBS` | `50` | Finished API jobs kept in memory; an older finished job is dropped and returns 404 |

## Recommender: run locally

Closet Canvas Recommender shows a slate of five garments, ranked best to worst by the model.
You rank the five, the model learns from your ranking, and it builds the next slate. A session
settles after two unchanged slates, or when you press Stop.

The app runs on the 1,000-item catalog, on your own machine, with no login. The simulator checks the
learning loop against synthetic users. It is not evidence about real taste. The pilot
(`docs/pilot-protocol.md`) is what will provide that.

### 1. Prerequisites

| Tool | Version | Check |
|---|---|---|
| Python | 3.12 or newer | `python3 --version` |
| [uv](https://docs.astral.sh/uv/) | any recent | `uv --version` |
| Node.js | 22 (the version CI uses) | `node --version` |
| make | any | `make --version` |
| Docker | recent (only for `make up`) | `docker --version` |

Linux or macOS. On Windows, use WSL2 and run everything below inside it.

### 2. Get the data

`data/` is gitignored, so the catalog is not in this repository. The app needs two things:

```
data/
  embeddings/embeddinggemma2_1k_v1/   # product_catalog.parquet, product_embeddings.npy,
                                      # product_ids.json, manifest.json
  images/                             # one JPEG per product (1,000 files)
```

- **Embeddings:** copy the `embeddinggemma2_1k_v1/` directory from the project owner into
  `data/embeddings/`. The script that produced it is not in this repository, so it cannot be
  rebuilt from here.
- **Images:** after the embeddings are in place, download the product images:

  ```bash
  uv sync --locked
  uv run --locked python scripts/cache_images.py
  ```

  This needs internet access. It writes to `data/images/`, retries failed downloads, and prints
  the failure count. Failures are listed in `data/images/failures.jsonl`.
- **Licence:** the products come from Amazon Reviews 2023. Read `docs/pilot-data-notice.md` before
  sharing the images.

Without the embeddings the API stops at startup. Without the images the app runs, and the browser
loads each product picture from the image host (Amazon's CDN), which then sees the user's IP address.

### 3. Install

```bash
uv sync --locked          # Python dependencies (installs PaddleOCR too, so it is large)
```

`make dev` and `make ui` run `npm ci` in `frontend/` first, so the UI dependencies install automatically.

### 4. Run it (development)

```bash
make dev
```

- Open **http://127.0.0.1:5173** (the UI).
- API documentation: http://127.0.0.1:8000/docs.
- Stop both servers with Ctrl+C.

To run them in two terminals instead: `make api` in one, `make ui` in the other.

### 5. Run it (container)

This serves the built UI and the API from one container on port 8000:

```bash
mkdir -p data/local/evaluation
sudo chown 10001:10001 data/local/evaluation   # the container user must be able to write here (Linux)
make up                                        # build the image (takes a few minutes) and start it
```

- Open **http://127.0.0.1:8000**.
- Stop with Ctrl+C, or run `docker compose --profile local down`.
- If the evaluation log cannot be written, check the ownership of `data/local/evaluation`.

### 6. Use it

1. The Play page shows five garments. Use the arrows to order them, most preferred first.
2. Press **Confirm ranking**. The model learns from the ranking and shows the next slate.
3. The round counter shows progress up to 30 rounds.
4. After two confirmed slates in a row with no change in order, the session settles. Press
   **Keep ranking** to continue, or **Stop**.
5. **Stop** shows your picks and an optional 1–5 survey on how well they match your taste. It then
   deletes the session.

### 7. Data and reset

- Your rankings live only in `data/local/sessions/`. Stop deletes them. Stopping the server deletes
  all sessions. Starting the server also clears leftovers.
- The anonymised evaluation log (`data/local/evaluation/*.jsonl`) is kept. It has no names, no
  contact details, and no session ID. Back it up with
  `uv run --locked python scripts/backup_evaluation_log.py data/local/evaluation data/local/backups`.
  Do not delete it during a pilot.
- Read `docs/pilot-data-notice.md` for the full list of what is stored.

### 8. Security

Both servers bind to `127.0.0.1` only, and there is no login. The machine is the access boundary.
Do not change the bind address, or run the API behind a proxy, without adding authentication first.
Run one API worker: the server refuses to start if `WEB_CONCURRENCY` is greater than 1.

### 9. Configuration (optional)

Set these as environment variables before `make dev` or `make api`. All have defaults.

| Variable | Default | Meaning |
|---|---|---|
| `CC_POLICY` | `btucb` | Serving policy: `btucb`, `linucb`, `greedy`, `random` |
| `CC_ARM_MODE` | `learned` | `learned` for every session, or `ab` for a 50/50 learned vs random split |
| `CC_DISPLAY_ORDER` | `model` | `model` shows the rank order, `random` a seeded shuffle, `ab` a 50/50 split per session |
| `CC_SIM_ENABLED` | `true` | Enable the Simulator page and its API. Set `false` to disable |
| `CC_REPEAT_PENALTY` | `0.5` | Score penalty per earlier showing of a product |
| `CC_MAX_SHOWINGS` | `2` | Hard cap on showings of one product per session |
| `CC_TEMPERATURE` | `2.0` | Softmax temperature for every slate after the first (the first is argmax); set by the S0 sweep |
| `CC_SEED` | `0` | Seed for the per-request random generator |
| `CC_CATALOG_DIR` | `data/embeddings/embeddinggemma2_1k_v1` | Catalog directory |
| `CC_IMAGE_DIR` | `data/images` | Image directory |
| `CC_SESSION_DIR` | `data/local/sessions` | Session data (deleted on Stop and at start/stop) |
| `CC_EVALUATION_DIR` | `data/local/evaluation` | Evaluation log (kept) |

The size-chart pipeline below uses its own settings (`.env`) and does not need these.

### 10. Troubleshooting

- **API stops at startup with `FileNotFoundError: Metadata file does not exist: .../product_catalog.parquet`:**
  the embeddings are not in `data/embeddings/embeddinggemma2_1k_v1/`. See step 2.
- **Product pictures are missing:** run `scripts/cache_images.py` (step 2).
- **Port 8000 or 5173 already in use:** stop the other process, or change the port in `Makefile`.
- **The UI cannot reach the API:** check http://127.0.0.1:8000/health. The Vite dev server proxies
  `/api` to port 8000.
- **Container exits on start:** run `docker compose --profile local logs recommender`.

## Testing

Full local check (Python tests, ruff, frontend typecheck, build, unit tests and browser tests):

```bash
make test
```

`make test` runs the browser tests, which need a one-time browser install:
`cd frontend && npx playwright install chromium`. The browser tests start the API on the 1,000-item
catalog, so the embeddings must be in place. To run them on the tiny fixture catalog instead,
set `CC_CATALOG_DIR=tests/fixtures/catalog_tiny`. Python tests need no data; the tests that read the
real catalog are skipped when it is missing:

```bash
uv run --locked python -m pytest tests -q -m "not integration"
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
