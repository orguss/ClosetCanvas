FROM python:3.12-slim

WORKDIR /app

RUN pip install uv

COPY pyproject.toml README.md ./
COPY main.py ./main.py
COPY data ./data
COPY uv.lock ./uv.lock

RUN uv sync --locked --no-dev

EXPOSE 8000

CMD ["uv", "run", "fastapi", "run", "main.py", "--host", "0.0.0.0", "--port", "8000"]
