import json
import os

from tqdm import tqdm

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - optional for minimal environments
    hf_hub_download = None

from app.services.ocr import extract_text_from_image


def download_dataset_file(repo_id: str, filename: str, token: str | None = None) -> str:
    if os.path.exists(filename):
        return filename

    if hf_hub_download is None:
        raise ImportError(
            "huggingface_hub is required to download dataset files. Install project dependencies or keep the dataset file locally."
        )

    if not token:
        raise FileNotFoundError(
            f"Dataset file '{filename}' not found locally and no HF_TOKEN was provided."
        )

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=token,
    )


def load_dataset_items(file_path: str, start: int = 0, limit: int | None = None):
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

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


def get_last_image_url(item):
    images = item.get("images") or []
    if not images:
        return None
    return (
        images[-1].get("hi_res") or images[-1].get("large") or images[-1].get("thumb")
    )


def extract_text_from_url(image_url):
    if not image_url:
        return ""
    return extract_text_from_image(image_url)


def process_items(items: list, desc: str = "Processing images") -> list:
    """Run OCR on the last image of each dataset item."""
    results = []
    for item in tqdm(items, desc=desc):
        image_url = get_last_image_url(item)
        results.append(
            {
                "parent_asin": item.get("parent_asin"),
                "name": item.get("title"),
                "image_url": image_url,
                "image_text": extract_text_from_url(image_url),
            }
        )
    return results
