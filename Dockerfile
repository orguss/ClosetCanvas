# Multi-stage build: stage 1 builds the React UI, stage 2 runs the Closet Canvas web app
# and serves the built UI from the same origin (no separate web server).

FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app

# opencv-contrib-python and paddlepaddle, which the sizing jobs load, need these at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md uv.lock ./
COPY src ./src
RUN uv sync --locked --no-dev

COPY --from=frontend /frontend/dist ./frontend/dist

# Catalog is mounted read-only at /data/catalog. Session data is ephemeral (deleted on
# Stop and at startup); the evaluation log is a bind mount at /data/local/evaluation.
# The sizing jobs cache OCR weights in ~/.paddlex and the dataset in ~/.cache/huggingface;
# owning them here lets the named volumes mounted over them start writable.
RUN useradd --system --uid 10001 --home-dir /app app \
    && mkdir -p /data/local/sessions /data/local/evaluation /app/.paddlex /app/.cache/huggingface \
    && chown app /data/local/sessions /data/local/evaluation /app/.paddlex /app/.cache /app/.cache/huggingface
ENV PYTHONUNBUFFERED=1 \
    CC_CATALOG_DIR=/data/catalog \
    CC_SESSION_DIR=/data/local/sessions \
    CC_EVALUATION_DIR=/data/local/evaluation \
    CC_IMAGE_DIR=/data/images \
    CC_UI_DIST_DIR=/app/frontend/dist
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD /app/.venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the venv binary directly: `uv run` needs a writable cache, which the non-root user lacks.
CMD ["/app/.venv/bin/fastapi", "run", "src/closet_canvas/web.py", "--host", "0.0.0.0", "--port", "8000"]
