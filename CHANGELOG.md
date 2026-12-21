# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions match the `version`
field in `pyproject.toml`. Bumping that version on `main` publishes a Docker image tagged with
it and creates a GitHub Release whose notes are that version's section below.

## [Unreleased]

### Added

- Department question at session start (Men, Women, or Prefer not to say). It filters the
  session's slates and is not written to the evaluation log (ADR 0010, protocol amendment 1).
- Onboarding: the user picks 3 of a fixed 9-product template before the first slate. The
  picks seed the learned preference. The template is spread over the most typical half of
  the section's catalog (`src/closet_canvas/recommendation/domain/onboarding.py`).
- API: `POST /api/v1/sessions` takes `department` and `onboard`. New
  `GET` and `POST /api/v1/sessions/{id}/onboarding`. Session status returns `department` and
  `onboarding_required`.

### Changed

- One package, `closet_canvas`, split by feature area (kernel, catalog, recommendation,
  evaluation, sizing, platform), each with domain, application and adapter modules. The
  `rl_recommender` and `sim` packages and the `app/` directory are gone.
- One web app (`closet_canvas.web`) serves the recommender API, the simulator, the built UI
  and, with `CC_SIZING_ENABLED=true`, the size-extraction job routes. The size-chart API's
  own app, its `GET /` message and its `{"status": "chilling"}` health response are removed;
  `GET /health` returns `{"status": "ok"}`.
- One Docker image and one compose service, on 127.0.0.1 only. The size-chart API no longer
  listens on all interfaces.
- The size-extraction command is `python -m closet_canvas size-extraction`.
- Recommender API is session-based (`/api/v1/sessions`). The per-user endpoints
  (`/api/v1/users/...`, `top-picks`, `progress`, `history`) and `/api/v1/catalog/map` are removed.
- Stop rule: a session settles after two unchanged slates and ends on Stop or after 30 rankings.
- Serving: the first slate of a session is the argmax; later slates sample from a softmax at
  `CC_TEMPERATURE` (default 1.0, provisional until the pre-registered sweep). Showing cap 2 and
  repeat penalty 0.5 are unchanged (ADR 0002, revision 2; protocol amendment 2).
- Random baseline draws its pool uniformly. The regret reference is the whole catalog
  (benchmark protocol, Amendment 3). Earlier benchmark results are not comparable.
- Session data is deleted on Stop and at server start and stop. The anonymized evaluation log
  is kept (`data/local/evaluation/`).
- Simulator page is behind `CC_SIM_ENABLED` and loaded on demand.
- Local only: `make dev` and `make up` bind 127.0.0.1.
- Action pins: `actions/setup-node` pinned by commit SHA.

### Added

- Evaluation log writer, arm assignment (`CC_ARM_MODE=ab`), seeded per-request RNG and the
  session stop rule. Pilot protocol, analysis and dry-run scripts. Backup and restore scripts.
- HTTP load test and repeat-penalty sweep. Smoke benchmark and container smoke jobs in CI.
- ADRs 0007 (stop rule), 0008 (serving and logging), 0009 (session data, local only).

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
  once done, `GET /jobs` to list jobs, and `GET /health`; plus a CLI entrypoint (`python -m closet_canvas size-extraction`).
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

- RL apparel recommender (`src/closet_canvas/recommendation/`): ranks slates of 5 products from
  pairwise feedback. Bradley-Terry preference estimator (gradient, SGD with step decay, and MAP
  refit variants), Greedy, LinUCB and Random policies, Plackett-Luce slate sampling with exact
  propensities, an exploration slice of the candidate pool, and seeded display shuffling.
- Recommender API (`src/closet_canvas/web.py`): user, slate, ranking, history, progress and catalog
  map endpoints under `/api/v1`, plus simulator runs with SSE progress events. Settings use the
  `CC_` prefix and do not require `HF_TOKEN`.
- React UI (`frontend/`): a Play page to rank slates with drag or up/down controls and a learning
  curve, and a Simulator page with CI-banded curves.
- Synthetic-user simulator and paired benchmark (`sim/`): regret, pairwise accuracy and coverage
  metrics; paired bootstrap confidence intervals; Holm correction; pre-registered protocol in
  `docs/benchmark-protocol.md`.
- Off-policy evaluation (IPS, SNIPS, doubly robust) with simulator validation.
- `Dockerfile` (multi-stage: UI build, then API serving the UI on one port) and
  the `docker-compose.yml` service (read-only catalog mount, storage volume).
- `GET /health` on the recommender API.
- Frontend CI job (typecheck, build, Vitest, Playwright) and ADRs 0001-0004.

- Simulator results: paired final-regret comparisons per persona with bootstrap CIs and Holm
  correction, Kendall tau and recovery-cosine curves, per-persona small multiples, and a
  live "watch one user" table.
- `GET /api/v1/users/{id}/top-picks`: top items by the current preference and by the preference
  after one update, backing the Play page's "Your top picks now" strip.
- `Makefile` targets: `make dev`, `make test`, `make up`.
- Build-only CI job for the `Dockerfile` image with a container smoke test.

### Fixed

- Learned policies sampled uniformly when serving at temperature above 0. Their selection
  probability marker (1.0) was used as the distribution. Slates now follow the softmax over scores.
  Earlier serving-temperature results (tau 0.5 and 1.0) are invalid and are being re-run.
- Random baseline now samples slates uniformly without replacement, with exact per-slot
  propensities; it previously picked diversity-ordered items deterministically.
- Recommender RNG is seeded from the run seed, so simulated runs reproduce.
- Learning metrics (pairwise accuracy, recovery cosine) are computed from the decision-time state,
  so they are held out from the round's feedback. Round numbers are 1-based.
- Simulator runs require at least 2 users per persona, so intervals are defined.
- Unknown simulator run IDs return 404 on the events stream (previously a broken stream).
- Unknown or malformed user and slate IDs return 404; unknown departments return 422.
- Benchmark runner pins BLAS to one thread per process to avoid oversubscription.

## [0.1.0] - 2026-09-08

### Added

- FastAPI app with `GET /health`, a Dockerfile, and the dataset converter script.
