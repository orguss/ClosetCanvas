# The data pipeline's command line. Build from the repository root:
# docker build -f pipeline/Dockerfile .                   (cache-images, load-catalog)
# docker build -f pipeline/Dockerfile --target sizing .   (size-extraction too)

FROM python:3.12-slim AS source
WORKDIR /app
RUN pip install --no-cache-dir uv
# uv checks the lockfile against every workspace member, so it needs all their manifests.
COPY pyproject.toml uv.lock ./
COPY lab/pyproject.toml lab/
COPY pipeline/pyproject.toml pipeline/
COPY pipeline/src ./pipeline/src
COPY shared ./shared
COPY site/pyproject.toml site/
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "closet_pipeline"]

FROM source AS sizing
# opencv-contrib-python and paddlepaddle load these at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN uv sync --locked --no-dev --package closet-pipeline --extra sizing

# Last, so a build without --target makes this one.
FROM source AS catalog
RUN uv sync --locked --no-dev --package closet-pipeline
