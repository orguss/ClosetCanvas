# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions match the `version`
field in `pyproject.toml`. Bumping that version on `main` publishes a Docker image tagged with
it and creates a GitHub Release whose notes are that version's section below.

## [Unreleased]

### Added

- Garment recommender with a session API under `/api/v1`: sessions, onboarding, slates,
  rankings, picks, Stop, product details and config.
- Bradley-Terry preference learning (`CC_PREFERENCE_VARIANT`: `gradient`, `sgd_decay`,
  `map_refit`) and four serving policies (`CC_POLICY`): BT-UCB (the default), LinUCB, Greedy
  and Random.
- Serving: the first slate of a session is the argmax; later slates sample from a softmax at
  `CC_TEMPERATURE` (default 2.0, set by the temperature sweep in
  `docs/results/temperature-sweep/`). Each earlier showing of a
  product costs a 0.5 score penalty, and a product is shown at most twice per session.
- Department question at session start (Men, Women or Prefer not to say). It filters the
  session's slates.
- Onboarding: the user picks 3 of 9 products spread over the catalog before the first slate.
  The picks seed the preference.
- Stop rule: a session settles after two unchanged slates and ends on Stop or after 30 rankings.
- Products, sessions, rankings and survey scores are stored in PostgreSQL 18
  (`CC_DATABASE_URL`, required). Sessions survive a restart and are kept until deleted, with a
  button on the page after Stop or `DELETE /api/v1/sessions/{id}`.
- `python -m closet_canvas migrate` updates the tables, and `load-catalog` makes a catalog
  directory the served catalog, leaving out products without a photo.
- A 409 from the session API carries a `code` that says why the request was refused.
- Pilot support: `make pilot`, a 50/50 learned vs random arm split (`CC_ARM_MODE=ab`), a
  display-order split (`CC_DISPLAY_ORDER`), a 1–5 survey after Stop, analysis and dry-run
  scripts, and an HTTP load test.
- React UI: a Play page (department question, onboarding, ranking by drag or up/down buttons,
  Stop and survey), a Simulator page (behind `CC_SIM_ENABLED`, loaded on demand) and an About
  page.
- Synthetic-user simulator and paired policy benchmark: regret, pairwise accuracy and coverage,
  paired bootstrap confidence intervals and Holm correction. Simulator runs over HTTP stream
  their progress as server-sent events.
- Off-policy evaluation (IPS, SNIPS, doubly robust) with simulator validation.
- Repeat-penalty, temperature and learner-drift sweeps, and ablation configs in
  `configs/ablation/`.
- Data-preparation scripts (`scripts/source_data/`, `scripts/raw_data/`,
  `scripts/processed_data/`) and a product-image cache (`scripts/cache_images.py`).
- Size-chart extraction (`python -m closet_canvas size-extraction`): downloads listings from a
  Hugging Face dataset, OCRs each item's last image with PaddleOCR, and has an LLM (via
  litellm) turn the text into a JSON size chart in centimeters, with a `gender` per item.
- Size labels are re-derived from bust (or waist) against a project-defined table; Boys, Girls
  and Toddler rows keep the printed label. Non-clothing items and OCR text without digits are
  dropped.
- Batched size extraction: OCR of one batch overlaps LLM standardization of the previous one,
  each batch is appended to a JSON-lines file, and `--overwrite` starts clean.
- Size-extraction jobs in the web app with `CC_SIZING_ENABLED=true`: `POST /jobs/size-extraction`,
  `GET /jobs/{job_id}`, `GET /jobs/{job_id}/results` and `GET /jobs`. Jobs run one at a time.
- `HF_TOKEN` is needed only for size extraction: the command checks it when it starts, and the
  web app checks it at startup when `CC_SIZING_ENABLED=true`.
- `scripts/extract_size_chart_images.py`: finds size-chart images from their OCR text.
- `docker-compose.yml`: Postgres, a setup step that updates the tables and loads the catalog, and
  the app on 127.0.0.1:8000, with named volumes for the database, OCR weights and the dataset
  cache.
- `Makefile` targets: `dev`, `pilot`, `api`, `ui`, `db`, `test` and `up`.
- Ruff lint and format, run by pre-commit.
- CI on pushes to `main` and on pull requests: ruff, pytest, frontend typecheck, build, unit and
  browser tests, a container smoke test, a smoke benchmark and an image build. Pushes to `main`
  publish the image to GHCR as `latest` and `sha-<commit>`; a version bump adds a version tag
  and a GitHub Release. PR titles are checked against Conventional Commits.
- Docs: design doc, model card, data flow, ADRs 0001-0011, evaluation method
  (`docs/evaluation.md`), pilot runbook and data notice, benchmark results.

### Changed

- The app is `closet_canvas.web` (was `main.py`) and serves the built UI at `/`.
- `GET /health` returns `{"status": "ok"}` (was `"chilling"`).
- The Docker image builds the UI in a first stage and runs as a non-root user (uid 10001) with a
  health check. It no longer copies `data/`; the catalog and images are mounted at run time.

### Removed

- `data/dataset_converter.py`. `scripts/source_data/convert_source_to_parquet.py` converts the
  source JSON-lines files to Parquet.

## [0.1.0] - 2026-09-08

### Added

- FastAPI app with `GET /health`, a Dockerfile, and the dataset converter script.
