# Common tasks. Requires uv, Node 22+ (for the frontend) and Docker (for `catalog` and `up`).

.PHONY: catalog up dev pilot lab api ui test

# Load data/ into Postgres, creating the tables first. Starts the database in a container and
# leaves it running. POSTGRES_PASSWORD comes from .env.
catalog:
	docker compose run --rm --build pipeline

# Postgres, the API and the built UI on http://127.0.0.1:8000 (loopback only).
up: catalog
	docker compose up --build --remove-orphans

# API on http://127.0.0.1:8000 (docs at /docs) and the Vite UI on http://127.0.0.1:5173.
# Both bind loopback only: there is no login, so the machine itself is the boundary.
# They read CC_DATABASE_URL.
dev:
	$(MAKE) -j2 api ui

# Pilot session: the same servers with the randomized arm and display-order splits.
# These are set for this run only; the app defaults stay "learned" and "model".
# The API runs without reload, so editing a file does not interrupt a tester.
pilot:
	CC_ARM_MODE=ab CC_DISPLAY_ORDER=ab $(MAKE) -j2 api ui FASTAPI=run

# `dev` plus the Simulator page and its API, which the live app does not have.
lab:
	VITE_SIMULATOR=true $(MAKE) -j2 api ui APP=lab/src/closet_lab/web.py

FASTAPI ?= dev
APP ?= site/src/closet_site/web.py

api:
	uv run fastapi $(FASTAPI) $(APP) --host 127.0.0.1 --port 8000

ui:
	cd site/frontend && npm ci && npm run dev -- --host 127.0.0.1

# Python tests, lint, then frontend typecheck/build, unit tests and e2e. Needs Postgres (see
# README, Testing).
test:
	uv run --locked python -m pytest -q -m "not integration"
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	cd site/frontend && npm run build && npm test && npm run e2e
