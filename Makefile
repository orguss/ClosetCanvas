# Common tasks. Requires uv, Node 22+ (for the frontend) and, for `up`, Docker.

.PHONY: dev api ui test up

# API on http://localhost:8000 (docs at /docs) and the Vite UI on http://localhost:5173.
dev:
	$(MAKE) -j2 api ui

api:
	uv run fastapi dev app/recommender_main.py

ui:
	cd frontend && npm ci && npm run dev

# Python unit tests, lint, then frontend typecheck/build, unit tests and e2e.
test:
	uv run --locked python -m pytest tests -q -m "not integration"
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	cd frontend && npm run build && npm test && npm run e2e

# Production-style run: one container serves the API and the built UI on http://localhost:8000.
up:
	docker compose --profile recommender up --build recommender
