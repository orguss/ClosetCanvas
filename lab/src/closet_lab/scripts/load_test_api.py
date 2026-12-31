"""HTTP load test: synthetic sessions against a running local server.

Each synthetic session creates a session, then loops: slate, ranking (unchanged
order), then Stop and delete. Latency is recorded per request type. The server must
already be running (make dev). Results are written as JSON to --output.

Run: uv run --locked python -m closet_lab.scripts.load_test_api --sessions 200 --concurrency 8
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import typer

app = typer.Typer(add_completion=False)
API = "/api/v1/sessions"


def _timed(
    client: httpx.Client,
    samples: dict[str, list[float]],
    label: str,
    method: str,
    url: str,
    **kwargs,
) -> httpx.Response:
    started = time.perf_counter()
    response = client.request(method, url, **kwargs)
    samples.setdefault(label, []).append((time.perf_counter() - started) * 1000)
    response.raise_for_status()
    return response


def run_session(base_url: str, rounds: int) -> tuple[dict[str, list[float]], int]:
    """Drive one synthetic session. Returns per-label latencies and the error count."""
    samples: dict[str, list[float]] = {}
    errors = 0
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        try:
            session_id = _timed(client, samples, "create", "POST", API).json()[
                "session_id"
            ]
            for _ in range(rounds):
                slate = _timed(
                    client, samples, "slate", "POST", f"{API}/{session_id}/slates"
                ).json()
                order = [item["product_id"] for item in slate["items"]]
                _timed(
                    client,
                    samples,
                    "ranking",
                    "POST",
                    f"{API}/{session_id}/slates/{slate['recommendation_id']}/ranking",
                    json={"ranked_product_ids": order},
                )
            _timed(client, samples, "stop", "POST", f"{API}/{session_id}/stop", json={})
            _timed(client, samples, "delete", "DELETE", f"{API}/{session_id}")
        except httpx.HTTPError:
            errors += 1
    return samples, errors


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "n": int(array.size),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(array.max()),
    }


@app.command()
def main(
    base_url: str = "http://127.0.0.1:8000",
    sessions: int = 200,
    rounds: int = 5,
    concurrency: int = 8,
    output: Path = Path("results/load-test.json"),
) -> None:
    started = time.perf_counter()
    merged: dict[str, list[float]] = {}
    total_errors = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for samples, errors in pool.map(
            lambda _: run_session(base_url, rounds), range(sessions)
        ):
            total_errors += errors
            for label, values in samples.items():
                merged.setdefault(label, []).extend(values)
    result = {
        "base_url": base_url,
        "sessions": sessions,
        "rounds_per_session": rounds,
        "concurrency": concurrency,
        "session_errors": total_errors,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "latency": {label: _summary(values) for label, values in merged.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
