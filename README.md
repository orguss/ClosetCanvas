# Closet Canvas

Closet Canvas is a personalized garment recommender. It shows a slate of five garments, ranked
best to worst by the model. You rank the five, the model learns from your ranking, and it builds
the next slate. It runs on a 1,000-item catalog, on your own machine, with no login.

The simulator checks the learning loop against synthetic users. It is not evidence about real
taste. `docs/evaluation.md` describes how the offline benchmark and the pilot with human testers
are measured and analysed.

The repository also holds a size-chart extraction pipeline, described under
[Size extraction](#size-extraction).

## Project structure

Everything is one Python package, `closet_canvas` (under `src/`), split by feature area. One web
app serves the recommender API, the simulator, the built UI and, when enabled, the
size-extraction jobs. Products and sessions are in Postgres. One command line updates the
database, loads the catalog and runs size extraction. Each feature area has `domain/`
(model and pure logic), `application/` (use cases) and `adapters/` (HTTP, storage, files,
external services).

```
src/closet_canvas/
  kernel/          # validators shared by every area
  catalog/         # Product, ProductCatalog, catalog directory loading, the products table,
                   # image cache, attributes
  recommendation/  # preference learning, feedback, slates, policies, sessions; Postgres
                   # and in-memory storage, HTTP routes, web settings (CC_ prefix)
  evaluation/      # simulated users, harness, benchmark, metrics, off-policy checks;
                   # simulator runs and routes
  sizing/          # OCR, dataset download, LLM standardizer, pipeline, jobs; HTTP routes,
                   # the size-extraction command, sizing settings (HF_TOKEN)
  platform/        # structured logging, the database connection
  migrations/      # Alembic migrations
  web.py           # the web app: wires every area's routes and serves the built UI
  cli.py           # the command line (python -m closet_canvas)
frontend/          # Vite + React UI: Play, Simulator and About pages
configs/           # benchmark and ablation configs
docs/              # design doc, ADRs, evaluation method, pilot runbook, results
scripts/           # data preparation, benchmark and sweep runners, pilot tools,
                   # extract_size_chart_images.py
tests/             # unit and API tests
.env.example       # the database password and size-extraction settings, to copy to .env
Dockerfile         # the web app and built UI in one image
docker-compose.yml
```

## Prerequisites

| Tool | Version | Check |
|---|---|---|
| Python | 3.12 or newer | `python3 --version` |
| [uv](https://docs.astral.sh/uv/) | any recent | `uv --version` |
| Node.js | 22 (the version CI uses) | `node --version` |
| make | any | `make --version` |
| Docker | recent, with Compose | `docker compose version` |

Without Docker, use any PostgreSQL 18 server (see [Database](#3-database)).

Linux or macOS. On Windows, use WSL2 and run everything below inside it.

Size extraction also needs:

- A Hugging Face token (`HF_TOKEN`).
- An LLM that [litellm](https://docs.litellm.ai/) can call: [Ollama](https://ollama.com/) running
  locally (default model `ollama/qwen2.5:7b`), or an API key for a hosted provider (Gemini,
  OpenAI, etc.).

## Setup

### 1. Install

```bash
uv sync --locked              # Python dependencies (installs PaddleOCR too, so it is large)
uv run pre-commit install     # ruff check and format on every commit
```

`make dev` and `make ui` run `npm ci` in `frontend/` first, so the UI dependencies install
automatically. `make test` does not (see [Testing](#testing)).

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
  uv run --locked python scripts/cache_images.py
  ```

  This needs internet access. It writes to `data/images/`, retries failed downloads, and prints
  the failure count. Failures are listed in `data/images/failures.jsonl`.
- **Licence:** the products come from Amazon Reviews 2023. Read `docs/pilot-data-notice.md` before
  sharing the images.

A product without a photo is left out of the served catalog.

### 3. Database

```bash
cp .env.example .env          # then set POSTGRES_PASSWORD
make db                       # Postgres on 127.0.0.1:5432, tables updated, catalog loaded
```

`make up` does this itself. `make dev` and `make pilot` run the app outside Docker and need the
address, with the same password:

```bash
export CC_DATABASE_URL=postgresql://closetcanvas:<password>@127.0.0.1/closetcanvas
```

With a Postgres server of your own, set `CC_DATABASE_URL` to it and run:

```bash
uv run python -m closet_canvas migrate
uv run python -m closet_canvas load-catalog data/embeddings/embeddinggemma2_1k_v1 data/images
```

Both can be run again at any time. The app reads the catalog when it starts, so restart it after a
load. A product missing from the new catalog is then no longer offered, and saved sessions that show
it keep working.

### 4. Size extraction only

Fill in `HF_TOKEN` in `.env` (see
[Size-extraction configuration](#size-extraction-configuration)).

If you use Ollama, pull the model and start the server:

```bash
ollama pull qwen2.5:7b
ollama serve
```

## Run the recommender

### Development

```bash
make dev
```

- Open **http://127.0.0.1:5173** (the UI).
- API documentation: http://127.0.0.1:8000/docs.
- Stop both servers with Ctrl+C.

To run them in two terminals instead: `make api` in one, `make ui` in the other. Under `make dev`
and `make api` the API reloads when a Python file changes.

For a pilot, run `make pilot` and follow `docs/pilot-runbook.md`. It starts the same two servers
with the pilot settings and serves the API without reload.

### Container

This runs Postgres and the app, which serves the API and the built UI on port 8000. Both are
published on 127.0.0.1 only. It needs `POSTGRES_PASSWORD` in `.env`:

```bash
make up
```

- Open **http://127.0.0.1:8000**.
- Stop with Ctrl+C, or run `docker compose down`. Both keep the database.

Each start updates the tables and loads the catalog from `data/` before the app starts.

To serve the size-extraction jobs from the container, put `HF_TOKEN` in `.env` and run
`CC_SIZING_ENABLED=true make up`.

- **Ollama on the host:** `docker-compose.yml` sets `OLLAMA_API_BASE=http://host.docker.internal:11434`
  and adds the `host-gateway` mapping, so the container reaches Ollama running on your machine.
  Pull the model on the host first (`ollama pull qwen2.5:7b`). For a hosted model, set its API
  key in `.env` and point `SIZE_PARSER_MODEL` at it.
- **Caches:** PaddleOCR downloads its model weights on first use into `/app/.paddlex`, and the
  dataset file is cached in `/app/.cache/huggingface`. The named volumes `paddlex-models` and
  `hf-cache` keep both across container restarts.
- **Podman:** Podman builds OCI-format images by default and ignores the Dockerfile's
  `HEALTHCHECK`. `docker-compose.yml` declares the same check under `healthcheck:`, so it runs
  under Podman too.

## Use the recommender

1. **Section.** The Play page asks which section to show: **Men**, **Women** or **Prefer not to
   say**. The answer limits the session's products to that section; **Prefer not to say** keeps
   the whole catalog.
2. **Onboarding.** Nine products spread across the catalog appear. Pick the three you like most
   and press **Use these three**. The first slate is based on them.
3. **Rank.** The slate shows five garments. Order them, most preferred first, by dragging or with
   the arrows, then press **Confirm ranking**. The model learns from the ranking and shows the next
   slate. The round counter shows progress up to 30 rounds.
4. **Settle.** After two confirmed slates in a row with no change in order, the session settles
   and a banner shows your current picks. Settling does not end the session: press **Keep
   ranking** to continue, or **Stop**.
5. **Stop.** **Stop** (in the header at any time, or in the banner) shows your picks and an
   optional 1–5 survey on how well they match your taste. The 30th ranking ends the session the
   same way. The last page has a button that deletes the session.

A session survives a page reload and a server restart.

The **Simulator** page (shown while `CC_SIM_ENABLED` is true, the default) runs synthetic users
through the learning loop and plots the results per persona. The **About** page summarizes the
method.

## Recommender configuration

The recommender reads these environment variables. All but `CC_DATABASE_URL` have defaults. `make dev` and
`make api` read them from the shell environment only; they do not read `.env`. Under `make up`,
`docker-compose.yml` passes `CC_POLICY`, `CC_PREFERENCE_VARIANT`, `CC_ARM_MODE`,
`CC_DISPLAY_ORDER`, `CC_TEMPERATURE`, `CC_SIM_ENABLED` and `CC_SIZING_ENABLED` from the shell or
`.env`, passes any other `CC_` line from `.env` only, and sets the database address and the image
directory itself.

| Variable | Default | Meaning |
|---|---|---|
| `CC_DATABASE_URL` | _(required)_ | Postgres address, `postgresql://user:password@host/name` |
| `CC_POLICY` | `btucb` | Serving policy for new sessions: `btucb`, `linucb`, `greedy`, `random` |
| `CC_PREFERENCE_VARIANT` | `gradient` | Preference update after each ranking: `gradient`, `sgd_decay`, `map_refit` |
| `CC_ARM_MODE` | `learned` | `learned` for every session, or `ab` for a 50/50 learned vs random split |
| `CC_DISPLAY_ORDER` | `model` | `model` shows the rank order, `random` a seeded shuffle, `ab` a 50/50 split per session |
| `CC_SIM_ENABLED` | `true` | Enable the Simulator page and its API. Set `false` to disable |
| `CC_SIZING_ENABLED` | `false` | Enable the size-extraction job routes. The app then needs `HF_TOKEN` to start |
| `CC_REPEAT_PENALTY` | `0.5` | Score penalty per earlier showing of a product |
| `CC_MAX_SHOWINGS` | `2` | Hard cap on showings of one product per session |
| `CC_TEMPERATURE` | `2.0` | Softmax temperature for every slate after the first (the first is argmax); set by the temperature sweep (`docs/results/temperature-sweep/summary.json`) |
| `CC_SEED` | `0` | Seed for the per-request random generator |
| `CC_CORS_ORIGINS` | `["http://127.0.0.1:5173", "http://localhost:5173"]` | Browser origins allowed to call the API cross-origin, as a JSON list |
| `CC_IMAGE_DIR` | `data/images` | Image directory |

## Data

Sessions, rankings and survey scores stay in the database until the session is deleted.
`docs/pilot-data-notice.md` lists what is stored, and `docs/pilot-runbook.md` covers backup, restore
and deletion. `docs/adr/0011-postgres-storage.md` says where each kind of data lives and why.

## Security

Both servers bind to `127.0.0.1` only, and there is no login. The machine is the access boundary.
Do not change the bind address, or run the API behind a proxy, without adding authentication first.

## Troubleshooting

- **API stops at startup, naming `CC_DATABASE_URL`:** the variable is not set. See
  [Database](#3-database).
- **API stops at startup because the database has no products, or no `products` table:** run
  `make db`.
- **`make db` or `make up` fails with `FileNotFoundError: Metadata file does not exist`:** the
  embeddings are not in `data/embeddings/embeddinggemma2_1k_v1/`. See
  [Get the data](#2-get-the-data).
- **The password in `.env` is refused:** it is set when the database is first created. Use the
  original one, or change it with `ALTER USER` in `psql`.
- **Port 8000 or 5173 already in use:** stop the other process, or move the server. The API port
  is `--port` in the Makefile's `api` target; start the UI with `CC_API_URL` set to the new API
  address. The UI port is `server.port` in `frontend/vite.config.ts`.
- **The UI cannot reach the API:** check http://127.0.0.1:8000/health. The Vite dev server proxies
  `/api` and `/static` to `CC_API_URL` (default `http://127.0.0.1:8000`).
- **Container exits on start:** run `docker compose logs closetcanvas`.

## Size extraction

The size-extraction pipeline downloads product listings from a Hugging Face dataset, OCRs the
last image of each item with PaddleOCR, and uses an LLM (via [litellm](https://docs.litellm.ai/),
so Ollama, Gemini, OpenAI and other providers work) to turn the OCR text into a standardized JSON
size chart. It runs from the command line or as jobs in the web app.

### How the pipeline works

For each dataset item, in batches:

1. **OCR:** runs PaddleOCR on the item's last image, at the highest resolution the listing has.
2. **Standardize:** sends the OCR text and the product name to the LLM, which decides whether the
   item is clothing, sets a `gender` (`Men`, `Women`, `Boys`, `Girls`, `Toddler`, `Unisex` or
   `None`), and returns size rows (`size`, `bust`, `waist`, `hip`, `shoulder`, `sleeve_length`,
   `length`, all in centimeters). For `Boys`, `Girls` and `Toddler` the printed size label is
   kept. For every other gender the label is re-derived from the bust against a project-defined
   table (XS to 5XL, loosely modelled on EN 13402-3's bust girth intervals, not a cited
   standard); a row without bust uses waist + 13 cm, and a row with neither keeps its printed
   label. Items that are not clothing, have no size rows, or whose OCR text has no digits are
   dropped. Each output item carries `parent_asin`, `name`, `image_url`, `gender` and `sizes`.
3. **Batch and append:** the LLM standardizes one batch while OCR runs on the next. A batch's
   results are appended to the output file (JSON-lines) once its standardization is done and the
   next batch's OCR has finished; the last batch is written when its standardization is done. If
   every attempted item fails with an OCR or LLM error, the run fails.

### Command line

```bash
uv run python -m closet_canvas size-extraction --total 20 --batch-size 10
```

This downloads the dataset, processes items in batches of 10, and appends the result to
`results/processed_sizes.jsonl`, one JSON object per line. The command checks `HF_TOKEN` when it
starts.

| Flag | Default | Description |
|---|---|---|
| `--total` | `20` | Total number of dataset items to process (1 to 500) |
| `--batch-size` | `10` | Items per batch (1 to 100) |
| `--repo-id` | `orguss/cc_data` | Hugging Face dataset repo id |
| `--filename` | `cc_sample_data.json` | Dataset file within the repo |
| `--output` | `results/processed_sizes.jsonl` | Where to append the result (JSON-lines) |
| `--parser-model` | `$SIZE_PARSER_MODEL` or `ollama/qwen2.5:7b` | Any litellm model string, e.g. `ollama/qwen2.5:7b`, `gemini/gemini-1.5-flash`, `gpt-4o-mini` |
| `--overwrite` | off | Discard any existing `--output` file instead of appending to it |

Re-running the command appends new results to the existing output file, with no deduplication by
`parent_asin`. Pass `--overwrite` to start clean.

### HTTP jobs

```bash
CC_SIZING_ENABLED=true make api
```

The size-extraction routes load only with `CC_SIZING_ENABLED=true`, and the web app then checks
`HF_TOKEN` at startup. The web app loads the recommender catalog at startup too, so the catalog
must be in place (see [Get the data](#2-get-the-data)).

A run can take minutes to hours, so the HTTP layer queues it as a background job and lets you poll
for status and results:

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

Body fields for `POST /jobs/size-extraction` (both optional):

| Field | Default | Description |
|---|---|---|
| `total` | `20` | Total items to process (1 to 500) |
| `batch_size` | `10` | Items per batch (1 to 100) |

The dataset and the model come from the server's settings (`DATASET_REPO_ID`, `DATASET_FILENAME`,
`SIZE_PARSER_MODEL`), so a caller cannot point the server's tokens at another repo or provider. A
request with any other field is rejected with 422. A job returns its results over HTTP and writes
no file.

Jobs run one at a time (a single background worker), which is also what makes sharing one
PaddleOCR instance across requests safe. Job state is in memory only and does not survive a server
restart. The server keeps the last `MAX_FINISHED_JOBS` finished jobs; an older one returns 404.

### Find size-chart images

`scripts/extract_size_chart_images.py` finds the size-chart image(s) of each item with PaddleOCR
only: every image is OCR'd, and one whose text looks like a clothing measurement table (several
measurement words, many numbers, no shoe/jewelry/watch words) is saved as
`<out>/size_charts/<parent_asin>_<position>.jpg`. It downloads the dataset with the same settings
(`HF_TOKEN`, `DATASET_REPO_ID`, `DATASET_FILENAME`).

```bash
uv run python -m scripts.extract_size_chart_images --out data/size_charts --start 0 --limit 500
```

An image counts as a chart when its OCR text has at least `--min-sizes` distinct size labels (S,
M, L, XL, ...), `--min-measures` measurement words (bust, waist, cm, ...) and `--min-numbers`
numbers, and doesn't mention shoes, feet, rings, watches or similar (unless
`--include-non-clothing`). Pick a preset, then override any single threshold:

| Preset | sizes | measures | numbers | Effect |
|---|---|---|---|---|
| `loose` (default) | 0 | 3 | 12 | More images; also keeps numeric and age-based tables, with more borderline ones |
| `strict` | 3 | 3 | 12 | Fewer, cleaner images; misses tables without S/M/L labels |

```bash
# stricter than the preset: require 5 size labels and 20 numbers
uv run python -m scripts.extract_size_chart_images --preset strict --min-sizes 5 --min-numbers 20
```

Raising a number makes it stricter (fewer images, fewer false positives); lowering it is looser.
These presets are heuristics that have not been validated against human labels, so spot-check the
first batch.

`results.csv` records every processed image with its OCR text and counts (`sizes`, `measures`,
`numbers`), and the run resumes from it. `charts.csv` lists only the charts. To re-apply a
different strictness without re-running OCR, pass the new settings with `--reclassify`:

```bash
uv run python -m scripts.extract_size_chart_images --preset strict --reclassify
```

Images that no longer pass are moved to `<out>/rejected/`; newly accepted ones are moved back from
`rejected/` or downloaded into `size_charts/`. Use the same strictness flags on later runs against
the same `--out`, or `size_charts/` will mix rules.

Paddle can segfault on some images. The script skips a crashing image on the next run, so wrap
long runs in a retry loop.

### Size-extraction configuration

The `size-extraction` command, the chart-image script and the web app with
`CC_SIZING_ENABLED=true` read these from the environment or from `.env` in the directory they run
from.

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | _(none)_ | Hugging Face token. Needed only for size extraction: the `size-extraction` command checks it when it starts, and the web app checks it at startup when `CC_SIZING_ENABLED=true`. The recommender runs without it |
| `DATASET_REPO_ID` | `orguss/cc_data` | Hugging Face dataset repo id |
| `DATASET_FILENAME` | `cc_sample_data.json` | Dataset file within the repo |
| `PIPELINE_OUTPUT_PATH` | `results/processed_sizes.jsonl` | Default output path (command line only) |
| `SIZE_PARSER_MODEL` | `ollama/qwen2.5:7b` | litellm model string used for size-chart standardization |
| `MAX_FINISHED_JOBS` | `50` | Finished HTTP jobs kept in memory; an older finished job is dropped and returns 404 |

## Testing

`make test` runs the full local check: Python tests, ruff, frontend typecheck, build, unit tests
and browser tests. It does not install the UI dependencies or the browser, so run this first:

```bash
cd frontend && npm ci && npx playwright install chromium && cd ..
make test
```

Tests that use the database start a throwaway Postgres server when `initdb` and `pg_ctl` are on
`PATH`. Otherwise set `TEST_DATABASE_URL` to a database whose name ends in `_test`; they empty its
tables. The browser tests need `CC_E2E_DATABASE_URL`, a database with the catalog loaded, and add
sessions to it.

Python tests need no data; the tests that read the real catalog are skipped when it is missing:

```bash
uv run --locked python -m pytest tests -q -m "not integration"
```

Drop the `-m "not integration"` filter to also run the one integration test, which runs real OCR
on a sample image URL. CI excludes it: it is slower and depends on that external URL staying
available.

## Commit messages

PR titles follow [Conventional Commits](https://www.conventionalcommits.org/)
(`feat: ...`, `fix: ...`, `ci: ...`); CI rejects a PR whose title does not. PRs are
squash-merged, so the title becomes the commit subject on `main`.

## CI

CI (`.github/workflows/ci.yml`) runs on pushes to `main` and on pull requests:

- **lint:** the PR title check (pull requests only), `ruff check` and `ruff format --check`.
- **test:** pytest without the integration test.
- **frontend:** typecheck, build and unit tests.
- **frontend-e2e:** the browser tests against a live API on the tiny fixture catalog.
- **recommender-image:** builds the image and runs one session against the container on the
  fixture catalog.
- **benchmark-smoke:** the smoke benchmark (`configs/benchmark-smoke.yaml`) on the fixture catalog.
- **docker:** builds the image. Pushes to `main` publish it to `ghcr.io/orguss/closetcanvas` as
  `latest` and `sha-<commit>`, so any run can be traced to the exact image that produced it.

## Versioning and CHANGELOG.md

Bumping `version` in `pyproject.toml` on `main` also tags the image with that version and
creates a GitHub Release. The release notes are that version's section of `CHANGELOG.md`,
and the publish fails if the section is missing. In the same PR as the bump: add the
section (`## [x.y.z] - YYYY-MM-DD`, newest first) and run `uv lock`, since `uv.lock`
records the project version and `uv sync --locked` fails when the two disagree.
