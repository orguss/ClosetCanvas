"""Download catalog product images once, with retries and failure records."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from closet_shared.catalog import photo_path
from closet_shared.kernel import validate_id

USER_AGENT = "ClosetCanvasImageCache/0.1"
FETCH_TIMEOUT_SECONDS = 20.0

Fetch = Callable[[str], bytes]


@dataclass(slots=True)
class CacheReport:
    downloaded: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)


def http_fetch(url: str) -> bytes:
    """Fetch one URL with a generic client name and a timeout."""
    from urllib.request import Request, urlopen

    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=FETCH_TIMEOUT_SECONDS) as response:  # noqa: S310
        return response.read()


def cache_images(
    items: Iterable[tuple[str, str | None]],
    directory: Path,
    *,
    fetch: Fetch = http_fetch,
    retries: int = 3,
    backoff_seconds: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> CacheReport:
    """Store ``{directory}/{product_id}.jpg`` for each ``(product_id, url)`` pair.

    Existing files are reused, so reruns are cheap. Failures are collected and
    written to ``failures.jsonl`` instead of stopping the run.
    """
    if retries < 1:
        raise ValueError("retries must be at least 1.")

    directory.mkdir(parents=True, exist_ok=True)
    report = CacheReport()

    for product_id, url in items:
        validate_id(product_id, "product_id")
        destination = photo_path(directory, product_id)

        if destination.is_file() and destination.stat().st_size > 0:
            report.reused.append(product_id)
            continue

        if not url:
            report.failed.append({"product_id": product_id, "error": "no image url"})
            continue

        error = _download_with_retries(
            url, destination, fetch, retries, backoff_seconds, sleep
        )

        if error is None:
            report.downloaded.append(product_id)
        else:
            report.failed.append({"product_id": product_id, "url": url, "error": error})

    if report.failed:
        with (directory / "failures.jsonl").open("w", encoding="utf-8") as handle:
            for record in report.failed:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    return report


def _download_with_retries(
    url: str,
    destination: Path,
    fetch: Fetch,
    retries: int,
    backoff_seconds: float,
    sleep: Callable[[float], None],
) -> str | None:
    last_error = "unknown error"

    for attempt in range(retries):
        try:
            payload = fetch(url)
        except Exception as exc:  # network errors vary; record and retry
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if not payload:
                last_error = "empty response"
            else:
                try:
                    _write_atomically(destination, payload)
                except OSError as exc:
                    # A disk error is this item's failure, not a reason to stop the batch.
                    return f"OSError: {exc}"
                return None

        if attempt < retries - 1:
            sleep(backoff_seconds * (2**attempt))

    return last_error


def _write_atomically(destination: Path, payload: bytes) -> None:
    """Write through a temp file and rename, so readers never see a partial JPEG."""
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def items_from_metadata(
    rows: Iterable[Mapping[str, object]],
) -> list[tuple[str, str | None]]:
    """Map catalog metadata rows to ``(parent_asin, main_image_url)`` pairs."""
    pairs = []
    for row in rows:
        url = row.get("main_image_url")
        pairs.append((str(row["parent_asin"]), str(url) if url else None))
    return pairs
