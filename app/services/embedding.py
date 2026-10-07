"""Create multimodal product embeddings with the EmbeddingGemma API."""

import base64
import json
import logging
import os
from collections.abc import Iterable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_API_URL = os.getenv(
    "EMBEDDING_API_URL",
    "https://misukisu-embeddinggemma-2-api.hf.space/embed",
)
VALID_DIMENSIONS = frozenset({128, 256, 512, 768})


def _read_image(image_url: str, timeout: float) -> bytes:
    request = Request(image_url, headers={"User-Agent": "ClosetCanvas/0.1"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Unable to download image {image_url!r}: {exc}") from exc


def _metadata_text(item: dict[str, Any]) -> str:
    """Serialize product metadata and standardized sizes into embedding text."""
    metadata = []
    for key, value in item.items():
        if key in {"image_url", "sizes", "embedding", "embedding_dimensions"}:
            continue
        if value is not None and value != "":
            metadata.append(f"{key}: {value}")

    sizes = item.get("sizes") or []
    if sizes:
        metadata.append("sizes:")
        for size in sizes:
            fields = ", ".join(
                f"{key}={value}"
                for key, value in size.items()
                if value is not None and value != ""
            )
            if fields:
                metadata.append(f"- {fields}")

    return "\n".join(metadata)


def create_embedding(
    item: dict[str, Any],
    api_url: str = DEFAULT_EMBEDDING_API_URL,
    dimensions: int = 256,
    timeout: float = 60,
) -> list[float]:
    """Embed one product image together with its metadata and size chart."""
    if dimensions not in VALID_DIMENSIONS:
        raise ValueError(
            f"dimensions must be one of {sorted(VALID_DIMENSIONS)}, got {dimensions}"
        )

    image_url = item.get("image_url")
    if not image_url:
        raise ValueError(
            f"Item {item.get('parent_asin', '<unknown>')} has no image_url"
        )

    payload = {
        "text": _metadata_text(item),
        "image_b64": base64.b64encode(_read_image(image_url, timeout)).decode("ascii"),
        "task_prefix": None,
        "dimensions": dimensions,
    }
    request = Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Embedding API request failed for {image_url!r}: {exc}") from exc

    embedding = result.get("embedding")
    if not isinstance(embedding, list) or not embedding:
        raise RuntimeError("Embedding API returned no embedding vector")
    if len(embedding) != dimensions:
        raise RuntimeError(
            f"Embedding API returned {len(embedding)} values; expected {dimensions}"
        )
    return embedding


def create_embeddings(
    items: Iterable[dict[str, Any]],
    api_url: str = DEFAULT_EMBEDDING_API_URL,
    dimensions: int = 256,
    timeout: float = 60,
) -> list[dict[str, Any]]:
    """Return copies of items with an ``embedding`` field added."""
    results = []
    for item in items:
        result = dict(item)
        result["embedding"] = create_embedding(
            item, api_url=api_url, dimensions=dimensions, timeout=timeout
        )
        result["embedding_dimensions"] = dimensions
        results.append(result)
    return results
