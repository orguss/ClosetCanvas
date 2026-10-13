"""Download dataset records and prepare their product images for OCR."""

import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from app.services.ocr import extract_text_from_image


def download_dataset_file(repo_id: str, filename: str, token: str | None = None) -> str:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=token,
    )


def load_dataset_items(
    file_path: str, start: int = 0, limit: int | None = None
) -> list[dict[str, Any]]:
    data = json.loads(Path(file_path).read_text(encoding="utf-8"))

    if isinstance(data, dict):
        if "items" in data and isinstance(data["items"], list):
            data = data["items"]
        elif "data" in data and isinstance(data["data"], list):
            data = data["data"]
        else:
            raise ValueError(
                'Expected a list of items or a dict containing an "items"/"data" list.'
            )

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of records, got {type(data).__name__}.")

    return data[start : start + limit] if limit is not None else data[start:]


def get_first_image_url(item: dict[str, Any]) -> str | None:
    images = item.get("images") or []
    if not images:
        return None
    return (
        images[0].get("hi_res") or images[0].get("large") or images[0].get("thumb")
    )


def get_embedding_image_url(item: dict[str, Any]) -> str | None:
    """Prefer the second image's high-resolution URL for embeddings."""
    images = item.get("images") or []
    if len(images) > 1 and images[1].get("hi_res"):
        return images[1]["hi_res"]
    return get_first_image_url(item)


def get_last_image_url(item: dict[str, Any]) -> str | None:
    """Backward-compatible helper for callers that explicitly need the last image."""
    images = item.get("images") or []
    if not images:
        return None
    return (
        images[-1].get("hi_res") or images[-1].get("large") or images[-1].get("thumb")
    )


def extract_text_from_url(image_url: str | None) -> str | None:
    if not image_url:
        return ""
    return extract_text_from_image(image_url)


def process_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run OCR on the first image of each dataset item."""
    results = []
    for item in items:
        image_url = get_first_image_url(item)
        results.append(
            {
                "parent_asin": item.get("parent_asin"),
                "main_category": item.get("main_category"),
                "title": item.get("title"),
                "name": item.get("title"),
                "features": item.get("features"),
                "description": item.get("description"),
                "images": item.get("images"),
                "categories": item.get("categories"),
                "details": item.get("details"),
                "image_url": image_url,
                "embedding_image_url": get_embedding_image_url(item),
                "image_text": extract_text_from_url(image_url),
            }
        )
    return results
