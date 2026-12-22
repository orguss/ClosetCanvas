# Common tasks. Requires uv, Node 22+ (for the frontend) and, for `up`, Docker.

.PHONY: dev pilot api ui test up db

# Postgres in a container with the tables and the catalog loaded, for `dev` and `pilot`.
# POSTGRES_PASSWORD comes from .env; CC_DATABASE_URL has to name the same password.
db:
	docker compose up --build setup

# API on http://127.0.0.1:8000 (docs at /docs) and the Vite UI on http://127.0.0.1:5173.
# Both bind loopback only: there is no login, so the machine itself is the boundary.
dev:
	$(MAKE) -j2 api ui

# Pilot session: the same servers with the randomized arm and display-order splits.
# The simulator is off, so no simulator run shares the process with tester sessions.
# These are set for this run only; the app defaults stay "learned", "model" and on.
# The API runs without reload, so editing a file does not interrupt a tester.
pilot:
	CC_ARM_MODE=ab CC_DISPLAY_ORDER=ab CC_SIM_ENABLED=false $(MAKE) -j2 api ui FASTAPI=run

FASTAPI ?= dev

api:
	uv run fastapi $(FASTAPI) src/closet_canvas/web.py --host 127.0.0.1 --port 8000

ui:
	cd frontend && npm ci && npm run dev -- --host 127.0.0.1

# Python unit tests, lint, then frontend typecheck/build, unit tests and e2e. Needs
# Postgres (see README, Tests).
test:
	uv run --locked python -m pytest tests -q -m "not integration"
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	cd frontend && npm run build && npm test && npm run e2e

# Postgres, the API and the built UI on http://127.0.0.1:8000 (loopback only).
up:
	docker compose up --build
