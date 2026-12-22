# The live app: the API and the built UI, served from one origin. Build from the
# repository root: docker build -f site/Dockerfile .

FROM node:22-slim AS frontend
WORKDIR /frontend
COPY site/frontend/package.json site/frontend/package-lock.json ./
RUN npm ci
COPY site/frontend/ ./
RUN npm run build

FROM python:3.12-slim AS build
WORKDIR /app
RUN pip install --no-cache-dir uv
# uv checks the lockfile against every workspace member, so it needs all their manifests.
COPY pyproject.toml uv.lock ./
COPY lab/pyproject.toml lab/
COPY pipeline/pyproject.toml pipeline/
COPY shared ./shared
COPY site/pyproject.toml site/
COPY site/src ./site/src
RUN uv sync --locked --no-dev --no-editable --package closet-site

FROM python:3.12-slim
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=frontend /frontend/dist ./ui
RUN useradd --system --uid 10001 --home-dir /app app
# Photos are mounted read-only at /data/images. Products and sessions are in Postgres.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    CC_IMAGE_DIR=/data/images \
    CC_UI_DIST_DIR=/app/ui
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "closet_site.web:app", "--host", "0.0.0.0", "--port", "8000"]
