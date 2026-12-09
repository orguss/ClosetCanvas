FROM python:3.12-slim

WORKDIR /app

# libgl1/libglib2.0 are required by opencv-contrib-python (pulled in by paddlex)/paddleocr at runtime;
# libgomp1 is required by paddlepaddle (normally vendored by torch, which we don't install)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md uv.lock ./
COPY main.py ./main.py
COPY app ./app
COPY src ./src

RUN uv sync --locked --no-dev

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD uv run --no-sync python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uv", "run", "--no-sync", "fastapi", "run", "main.py", "--host", "0.0.0.0", "--port", "8000"]
