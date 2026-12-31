"""
============================================================
create_raw_metadata_v2.py
------------------------------------------------------------
Purpose:
Read raw_metadata_V1.parquet in bounded batches, classify
products using conservative metadata rules and
Marqo-FashionSigLIP for ambiguous products, and create
separate accepted, rejected, and review outputs. A local
Gradio interface lets the user accept, reject, skip, or undo
review decisions. Manual decisions are persisted in SQLite.
------------------------------------------------------------
Usage:
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/create_raw_metadata_v2.py
  classify
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/create_raw_metadata_v2.py
  review
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/create_raw_metadata_v2.py
  finalize
> uv run --package closet-pipeline --extra data python pipeline/scripts/raw_data/create_raw_metadata_v2.py
  all
------------------------------------------------------------
Functionality:
- Classify products from raw metadata using text rules and
  image model inference.
- Create a checkpointed Parquet output for each batch.
- Provide a Gradio interface for reviewing ambiguous items.
- Persist manual review decisions in SQLite.
- Finalize the accepted, rejected, and review outputs into
  final Parquet files.
------------------------------------------------------------
Note:
- Images are downloaded when metadata rules cannot classify.
- Accepted text-clear products are not guaranteed to have a
  reachable image URL.
- SigLIP scores are similarity-derived scores, not
  calibrated probabilities.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import html
import json
import logging
import re
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import requests

# ---------------------------------------------------------------------------
# Configuration constants. Change these here; no separate configuration file is used.
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "1.0.0"
DEFAULT_OUTPUT_DIR = Path("data/raw/metadata_v2")
DEFAULT_MODEL_ID = "Marqo/marqo-fashionSigLIP"
DEFAULT_MODEL_DIR = Path("models/marqo-fashionSigLIP")
DEFAULT_BATCH_SIZE = 5_000
IMAGE_TIMEOUT_SECONDS = 30
IMAGE_MAX_RETRIES = 3
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_DESCRIPTION_CHARS = 1_500
DOWNLOAD_WORKERS = 32  # parallel downloads
PREPROCESS_WORKERS = 8  # parallel image decode/resize
GPU_BATCH_SIZE = 64  # images per GPU forward pass
USE_FP16 = True  # half-precision on CUDA
REVIEW_SERVER_HOST = "127.0.0.1"
REVIEW_SERVER_PORT = 7860

# A prediction is used only when both the leading softmax score and its margin pass.
# These are heuristic starting values, not calibrated confidence probabilities.
MIN_MODEL_SCORE = 0.55
MIN_MODEL_MARGIN = 0.12

ELIGIBLE_CLASSES: tuple[tuple[str, str], ...] = (
    ("dress", "a clothing garment that is a dress worn on the torso and legs"),
    ("shirt", "a clothing garment that is a shirt or button-down shirt"),
    ("t_shirt", "a clothing garment that is a t-shirt or tee"),
    ("blouse", "a clothing garment that is a blouse or women's top"),
    ("trousers", "a clothing garment that is trousers or pants"),
    ("jeans", "a clothing garment that is denim jeans"),
    ("shorts", "a clothing garment that is shorts"),
    ("skirt", "a clothing garment that is a skirt"),
    ("jacket", "a clothing garment that is a jacket or blazer"),
    ("coat", "a clothing garment that is a coat or outerwear"),
    ("sweater", "a clothing garment that is a sweater, pullover, or cardigan"),
    ("leggings", "a clothing garment that is leggings or non-underwear tights"),
    ("jumpsuit", "a clothing garment that is a jumpsuit or romper"),
    ("vest", "a clothing garment that is a vest or waistcoat"),
)
EXCLUDED_CLASSES: tuple[tuple[str, str], ...] = (
    ("shoes", "footwear such as shoes, boots, sandals, or slippers"),
    ("jewelry", "jewelry such as earrings, necklaces, rings, or bracelets"),
    ("bag", "a bag, handbag, backpack, purse, or wallet"),
    ("hat", "a hat, cap, beanie, or headwear accessory"),
    ("scarf", "a scarf or neck accessory"),
    ("belt", "a standalone belt accessory"),
    ("socks", "socks or hosiery"),
    ("underwear", "underwear, lingerie, bras, or briefs"),
    ("accessory", "a standalone fashion accessory or garment accessory"),
    ("hanger", "a clothes hanger or garment storage product"),
    ("fabric", "fabric, sewing supplies, or clothing-making materials"),
    ("other_non_clothing", "a product that is not a wearable clothing garment"),
)
AMBIGUOUS_CLASSES: tuple[tuple[str, str], ...] = (
    ("clothing_bundle", "a bundle, set, or outfit containing multiple clothing items"),
    ("costume", "a costume or dress-up outfit that needs scope review"),
    ("unclear", "a product whose identity cannot be determined from the image"),
)

ELIGIBLE_TITLE_TERMS = (
    "t-shirt",
    "t shirt",
    "tee shirt",
    "tee",
    "shirt",
    "blouse",
    "dress",
    "trouser",
    "pants",
    "jean",
    "shorts",
    "skirt",
    "jacket",
    "coat",
    "sweater",
    "pullover",
    "cardigan",
    "leggings",
    "jumpsuit",
    "romper",
    "blazer",
    "waistcoat",
    "vest",
    "overalls",
    "dungarees",
    "tunic",
    "hoodie",
    "sweatshirt",
    "top",
    "kurta",
    "kurti",
    "saree",
    "sari",
    "salwar kameez",
    "lehenga",
    "gown",
    "outerwear",
)
# These phrases identify the product itself as an excluded item. They are deliberately
# applied to the title rather than every metadata field to avoid rejecting garments
# that merely mention a belt, scarf, or other accessory in their feature text.
EXCLUDED_TITLE_PATTERNS = (
    r"\b(shoes?|sneakers?|trainers?|boots?|sandals?|slippers?|heels?)\b",
    r"\b(earrings?|necklaces?|bracelets?|rings?|jewelry|jewellery)\b",
    r"\b(handbags?|backpacks?|purses?|wallets?|tote bags?)\b",
    r"\b(hats?|caps?|beanies?)\b",
    r"\b(scarves?|scarfs|gloves?|mittens?)\b",
    r"\b(belts?)\b",
    r"\b(socks?|stockings?)\b",
    r"\b(bras?|brassieres?|panties|briefs|underwear|lingerie)\b",
    r"\b(clothes hangers?|garment hangers?|dress hangers?)\b",
    r"\b(sewing patterns?|fabric by the yard|sewing supplies)\b",
)
BUNDLE_PATTERNS = (
    r"\b(set of \d+|\d+[- ]piece set|matching set|outfit set|clothing set)\b",
    r"\b(bundle|assorted lot|mixed lot|complete outfit|costume set)\b",
    r"\b(top and bottom|shirt and pants|jacket and pants|two[- ]piece)\b",
)

LOGGER = logging.getLogger("closet_pipeline.classification")


@dataclass(frozen=True)
class TextDecision:
    status: str
    garment_type: str
    reason: str
    needs_image: bool


@dataclass(frozen=True)
class ImageDecision:
    status: str
    garment_type: str
    reason: str
    top_label: str
    top_score: float | None
    score_margin: float | None


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def configure_logging(verbose: bool = False) -> None:
    """Configure consistent terminal logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def json_default(value: Any) -> Any:
    """Convert common Arrow/Python values to JSON-compatible representations."""
    if isinstance(value, (datetime, Path)):
        return str(value)
    if hasattr(value, "as_py"):
        return value.as_py()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def normalize_text(value: Any) -> str:
    """Normalize a scalar or nested metadata value into searchable text."""
    if value is None:
        return ""
    if isinstance(value, dict):
        parts = [f"{k}: {normalize_text(v)}" for k, v in value.items() if v is not None]
        return " ".join(parts)
    if isinstance(value, (list, tuple, set)):
        return " ".join(normalize_text(item) for item in value if item is not None)
    return re.sub(r"\s+", " ", str(value)).strip()


def safe_slug(value: str) -> str:
    """Create a filesystem-safe short token."""
    token = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
    return token[:80] or "unknown"


def input_signature(path: Path) -> dict[str, Any]:
    """Return metadata used to detect an input file changing between resumable runs."""
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON through a temporary file to avoid exposing partial summaries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default)
    )
    temporary.replace(path)


def first_image_url(images_value: Any) -> str | None:
    """Choose the best available image URL from the metadata's image list."""
    if not isinstance(images_value, (list, tuple)):
        return None
    for preferred_key in ("hi_res", "large", "thumb"):
        for image_record in images_value:
            if isinstance(image_record, dict):
                candidate = image_record.get(preferred_key)
                if isinstance(candidate, str) and candidate.startswith(
                    ("https://", "http://")
                ):
                    return candidate
    for image_record in images_value:
        if isinstance(image_record, dict):
            for value in image_record.values():
                if isinstance(value, str) and value.startswith(("https://", "http://")):
                    return value
    return None


def source_product_url(parent_asin: Any) -> str | None:
    """Build a convenience Amazon product link when a parent ASIN is available."""
    asin = normalize_text(parent_asin)
    if re.fullmatch(r"[A-Z0-9]{10}", asin):
        return f"https://www.amazon.com/dp/{asin}"
    return None


# ---------------------------------------------------------------------------
# Text-based classification
# ---------------------------------------------------------------------------


def classify_from_text(record: dict[str, Any]) -> TextDecision:
    """Classify obvious products from metadata and route ambiguous products to images."""
    title = normalize_text(record.get("title")).lower()
    categories = normalize_text(record.get("categories")).lower()
    main_category = normalize_text(record.get("main_category")).lower()
    features = normalize_text(record.get("features")).lower()
    description = normalize_text(record.get("description")).lower()
    details = normalize_text(record.get("details")).lower()
    combined = " ".join(
        (title, categories, main_category, features, description, details)
    )
    category_values = record.get("categories")
    category_leaf = (
        normalize_text(category_values[-1]).lower()
        if isinstance(category_values, (list, tuple)) and category_values
        else ""
    )
    conflicting_leaf_category = any(
        re.search(pattern, category_leaf, flags=re.IGNORECASE)
        for pattern in (
            r"\b(shoes?|footwear|jewelry|jewellery|handbags?|bags?|backpacks?|wallets?)\b",
            r"\b(hats?|caps?|scarves?|belts?|socks?|gloves?|accessories)\b",
        )
    )

    if not title:
        return TextDecision(
            "REVIEW", "unknown", "Missing title; product identity is unclear.", True
        )

    if any(
        re.search(pattern, title, flags=re.IGNORECASE) for pattern in BUNDLE_PATTERNS
    ):
        return TextDecision(
            "REVIEW",
            "unknown",
            "Title suggests a bundle, set, or outfit requiring scope review.",
            True,
        )

    excluded_match = next(
        (
            pattern
            for pattern in EXCLUDED_TITLE_PATTERNS
            if re.search(pattern, title, flags=re.IGNORECASE)
        ),
        None,
    )
    eligible_matches = [
        term
        for term in ELIGIBLE_TITLE_TERMS
        if re.search(rf"\b{re.escape(term)}\b", title)
    ]

    # If a title clearly names both a garment and a different product being sold,
    # do not let a single positive keyword force acceptance.
    if (
        excluded_match
        and eligible_matches
        and re.search(r"\b(belt|scarf|tie|brooch|belted)\b", title)
        and not re.search(
            r"\b(belt|scarf|tie)\s+(for|only|accessory|replacement)\b", title
        )
    ):
        excluded_match = None
        """
        if excluded_match:
            return TextDecision(
                "REVIEW",
                "unknown",
                "Title contains both eligible-garment and excluded-product signals.",
                True,
            )
        """

    if excluded_match:
        return TextDecision(
            "REJECT",
            "excluded_product",
            "Title strongly identifies an excluded product type.",
            False,
        )

    if eligible_matches:
        if conflicting_leaf_category:
            return TextDecision(
                "REVIEW",
                "unknown",
                "Title suggests a garment but the most specific category suggests an excluded product; image evidence is needed.",
                True,
            )
        # Broad terms such as 'top', 'vest', or 'tee' are too ambiguous alone.
        broad_only = set(eligible_matches).issubset({"top", "tee", "vest"})
        supporting_garment_context = any(
            term in combined
            for term in (
                "clothing",
                "garment",
                "fabric",
                "sleeve",
                "waist",
                "chest",
                "hem",
                "denim",
                "cotton",
            )
        )
        if broad_only and not supporting_garment_context:
            return TextDecision(
                "REVIEW",
                "unknown",
                "Only broad garment terms were found; image evidence is needed.",
                True,
            )
        if any(
            re.search(pattern, title, flags=re.IGNORECASE)
            for pattern in BUNDLE_PATTERNS
        ):
            return TextDecision(
                "REVIEW",
                "unknown",
                "Possible multi-item bundle; image evidence and review are needed.",
                True,
            )
        garment_type = eligible_matches[0].replace(" ", "_")
        return TextDecision(
            "ACCEPT",
            garment_type,
            "Title explicitly identifies an eligible garment and no strong conflict was found.",
            False,
        )

    # Category paths alone do not decide the item. They can help explain why a case is ambiguous.
    if (
        "clothing" in categories
        or "apparel" in categories
        or "clothing" in main_category
    ):
        return TextDecision(
            "REVIEW",
            "unknown",
            "Clothing category is present, but title does not identify an eligible garment clearly.",
            True,
        )
    return TextDecision(
        "REVIEW",
        "unknown",
        "Text evidence does not establish an eligible garment or a clear exclusion.",
        True,
    )


# ---------------------------------------------------------------------------
# Image acquisition and model inference
# ---------------------------------------------------------------------------


def download_image(url: str, cache_dir: Path, identity: str) -> tuple[Path | None, str]:
    """Download and validate an image, returning its cached path and status."""
    if not url:
        return None, "missing_url"
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None, "invalid_url"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    target = cache_dir / f"{safe_slug(identity)}_{digest}.jpg"
    if target.exists() and target.stat().st_size > 0:
        try:
            from PIL import Image

            with Image.open(target) as image:
                image.verify()
            return target, "cached"
        except Exception:
            target.unlink(missing_ok=True)

    headers = {
        "User-Agent": "ClosetCanvasMetadataClassifier/1.0 (local research pipeline)"
    }
    last_status = "download_failed"
    for attempt in range(IMAGE_MAX_RETRIES + 1):
        try:
            response = requests.get(
                url, timeout=IMAGE_TIMEOUT_SECONDS, headers=headers, stream=True
            )
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if content_type and not content_type.startswith("image/"):
                last_status = f"not_image_content_type:{content_type}"
                response.close()
                continue
            temporary = target.with_suffix(".part")
            total = 0
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_IMAGE_BYTES:
                        raise ValueError(f"Image exceeded {MAX_IMAGE_BYTES} bytes")
                    output.write(chunk)
            response.close()
            from PIL import Image

            with Image.open(temporary) as image:
                image.verify()
            temporary.replace(target)
            return target, "downloaded"
        except Exception as exc:
            last_status = f"download_failed:{type(exc).__name__}:{exc}"
            LOGGER.debug("Image attempt %s failed for %s: %s", attempt + 1, url, exc)
            with contextlib.suppress(Exception):
                temporary.unlink(missing_ok=True)  # type: ignore[possibly-undefined]
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if (
                status_code is not None
                and 400 <= status_code < 500
                and status_code not in {408, 425, 429}
            ):
                break  # permanent client error (404, 403, ...): retrying cannot help
            if attempt < IMAGE_MAX_RETRIES:
                time.sleep(1.0 * (attempt + 1))
    return None, last_status[:500]


class FashionSigLIPClassifier:
    """Local wrapper for Marqo-FashionSigLIP zero-shot image classification."""

    def __init__(self, model_dir: Path, device_choice: str = "auto") -> None:
        """Load Marqo FashionSigLIP through OpenCLIP."""
        import open_clip
        import torch

        if not model_dir.exists():
            raise FileNotFoundError(
                f"Local model directory not found: {model_dir}. "
                f"Download it first with: "
                f"uv run hf download {DEFAULT_MODEL_ID} --local-dir {model_dir}"
            )

        if device_choice == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = device_choice

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False."
            )

        model_id = "hf-hub:Marqo/marqo-fashionSigLIP"

        LOGGER.info(
            "Loading %s through OpenCLIP on %s",
            DEFAULT_MODEL_ID,
            device,
        )

        self.torch = torch
        self.device = device

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_id,
            device=device,
        )
        self.tokenizer = open_clip.get_tokenizer(model_id)
        self.model.eval()

        self.classes = list(ELIGIBLE_CLASSES + EXCLUDED_CLASSES + AMBIGUOUS_CLASSES)
        self.labels = [description for _, description in self.classes]
        self.names = [name for name, _ in self.classes]

        # Cache normalized text embeddings once.
        text_inputs = self.tokenizer(self.labels).to(device)

        with torch.inference_mode():
            self.text_features = self.model.encode_text(
                text_inputs,
                normalize=True,
            )

        # Keep cached features on the model's device.
        self.text_features = self.text_features.to(device)

        LOGGER.info(
            "Loaded classifier with %d classes; text embedding shape=%s",
            len(self.classes),
            tuple(self.text_features.shape),
        )

    def _decide(
        self, top_index: int, top_score: float, second_score: float
    ) -> ImageDecision:
        """Apply the unchanged acceptance/rejection thresholds to one prediction."""
        margin = top_score - second_score
        top_name = self.names[top_index]

        eligible_names = {name for name, _ in ELIGIBLE_CLASSES}
        excluded_names = {name for name, _ in EXCLUDED_CLASSES}
        ambiguous_names = {name for name, _ in AMBIGUOUS_CLASSES}

        if (
            top_score < MIN_MODEL_SCORE
            or margin < MIN_MODEL_MARGIN
            or top_name in ambiguous_names
        ):
            return ImageDecision(
                "REVIEW",
                "unknown",
                f"Image model was inconclusive (top score={top_score:.3f}, margin={margin:.3f}, class={top_name}).",
                top_name,
                top_score,
                margin,
            )
        if top_name in eligible_names:
            return ImageDecision(
                "ACCEPT",
                top_name,
                f"Image model selected eligible garment class '{top_name}' (score={top_score:.3f}, margin={margin:.3f}).",
                top_name,
                top_score,
                margin,
            )
        if top_name in excluded_names:
            return ImageDecision(
                "REJECT",
                top_name,
                f"Image model selected excluded product class '{top_name}' (score={top_score:.3f}, margin={margin:.3f}).",
                top_name,
                top_score,
                margin,
            )
        return ImageDecision(
            "REVIEW",
            "unknown",
            "Image model returned an unsupported class.",
            top_name,
            top_score,
            margin,
        )

    @staticmethod
    def _error_decision(exc: Exception) -> ImageDecision:
        return ImageDecision(
            "REVIEW",
            "unknown",
            f"Image inference failed: {type(exc).__name__}: {exc}",
            "inference_error",
            None,
            None,
        )

    def _load_tensor(self, image_path: Path):
        """Decode and preprocess one image on the CPU (runs in worker threads)."""
        from PIL import Image, ImageOps

        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        return self.preprocess(image)

    def classify_many(self, image_paths: Sequence[Path]) -> list[ImageDecision]:
        """Classify many images in one GPU forward pass; failures are isolated per image."""
        results: list[ImageDecision | None] = [None] * len(image_paths)
        tensors: list[Any] = []
        positions: list[int] = []
        with ThreadPoolExecutor(max_workers=PREPROCESS_WORKERS) as pool:
            futures = [pool.submit(self._load_tensor, path) for path in image_paths]
            for position, future in enumerate(futures):
                try:
                    tensors.append(future.result())
                    positions.append(position)
                except Exception as exc:
                    LOGGER.warning(
                        "Image preprocessing failed for %s: %s",
                        image_paths[position],
                        exc,
                    )
                    results[position] = self._error_decision(exc)
        if tensors:
            try:
                pixel_values = self.torch.stack(tensors).to(
                    self.device, non_blocking=True
                )
                use_amp = USE_FP16 and self.device.startswith("cuda")
                with self.torch.inference_mode():
                    with self.torch.autocast(
                        device_type="cuda", dtype=self.torch.float16, enabled=use_amp
                    ):
                        image_features = self.model.encode_image(
                            pixel_values, normalize=True
                        )
                    logits = (
                        100.0 * image_features.float() @ self.text_features.float().T
                    )
                    probabilities = self.torch.softmax(logits, dim=-1)
                    top_values, top_indices = self.torch.topk(
                        probabilities, k=2, dim=-1
                    )
                top_values = top_values.cpu().tolist()
                top_indices = top_indices.cpu().tolist()
                for position, values, indices in zip(
                    positions, top_values, top_indices, strict=True
                ):
                    results[position] = self._decide(
                        int(indices[0]), float(values[0]), float(values[1])
                    )
            except Exception as exc:
                LOGGER.exception("Batched image inference failed")
                for position in positions:
                    results[position] = self._error_decision(exc)
        return [r for r in results if r is not None]

    def classify(self, image_path: Path) -> ImageDecision:
        """Single-image convenience wrapper around classify_many."""
        return self.classify_many([image_path])[0]


# ---------------------------------------------------------------------------
# Checkpointed Parquet classification
# ---------------------------------------------------------------------------

CLASSIFICATION_COLUMNS: dict[str, pa.DataType] = {
    "classification_source_row": pa.int64(),
    "classification_status": pa.string(),
    "clothing_type": pa.string(),
    "classification_method": pa.string(),
    "classification_reason": pa.string(),
    "classification_score": pa.float64(),
    "classification_margin": pa.float64(),
    "classification_top_label": pa.string(),
    "classification_image_checked": pa.bool_(),
    "classification_image_status": pa.string(),
    "classification_image_path": pa.string(),
    "classification_image_url": pa.string(),
    "classifier_version": pa.string(),
}


def ensure_output_schema(input_schema: pa.Schema) -> pa.Schema:
    """Extend the source schema with classification evidence fields."""
    names = set(input_schema.names)
    additions = [
        pa.field(name, dtype)
        for name, dtype in CLASSIFICATION_COLUMNS.items()
        if name not in names
    ]
    return pa.schema(list(input_schema) + additions) if additions else input_schema


def acquire_and_classify_images(
    items: Sequence[tuple[int, str | None, str]],
    model: Any,
    cache_dir: Path,
) -> dict[int, tuple[Path | None, str, ImageDecision | None]]:
    """Download images concurrently and classify them in GPU batches as they arrive."""
    results: dict[int, tuple[Path | None, str, ImageDecision | None]] = {}
    if not items:
        return results
    groups: dict[tuple[str, str], list[int]] = {}
    for index, url, identity in items:
        groups.setdefault((url or "", identity), []).append(index)

    outcome: dict[tuple[str, str], tuple[Path | None, str, ImageDecision | None]] = {}
    chunk_keys: list[tuple[str, str]] = []
    chunk_paths: list[Path] = []

    def flush() -> None:
        if not chunk_paths:
            return
        decisions = model.classify_many(chunk_paths)
        for key, path, decision in zip(chunk_keys, chunk_paths, decisions, strict=True):
            outcome[key] = (path, outcome[key][1], decision)
        chunk_keys.clear()
        chunk_paths.clear()

    pool = ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS)
    try:
        future_to_key = {
            pool.submit(download_image, url, cache_dir, identity): (url, identity)
            for url, identity in groups
        }
        for future in as_completed(future_to_key):
            key = future_to_key[future]
            path, status = future.result()
            outcome[key] = (path, status, None)
            if path is not None:
                chunk_keys.append(key)
                chunk_paths.append(path)
                if len(chunk_paths) >= GPU_BATCH_SIZE:
                    flush()
        flush()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    for key, indices in groups.items():
        for index in indices:
            results[index] = outcome[key]
    return results


def make_classified_table(
    source_batch: pa.RecordBatch,
    row_offset: int,
    model: FashionSigLIPClassifier,
    output_schema: pa.Schema,
    image_cache_dir: Path,
    stats: Counter[str],
) -> pa.Table:
    """Classify one Arrow batch and attach decisions while preserving source columns."""
    source_table = pa.Table.from_batches([source_batch])
    records = source_table.to_pylist()
    statuses: list[str] = []
    garment_types: list[str] = []
    methods: list[str] = []
    reasons: list[str] = []
    scores: list[float | None] = []
    margins: list[float | None] = []
    top_labels: list[str] = []
    image_checked_values: list[bool] = []
    image_statuses: list[str] = []
    image_paths: list[str | None] = []
    image_urls: list[str | None] = []
    source_rows: list[int] = []

    row_indices = [row_offset + i for i in range(len(records))]
    identities = [
        normalize_text(r.get("parent_asin")) or f"row_{ri}"
        for r, ri in zip(records, row_indices, strict=True)
    ]
    urls = [first_image_url(r.get("images")) for r in records]
    text_decisions = [classify_from_text(r) for r in records]
    for decision in text_decisions:
        stats[f"text_{decision.status.lower()}"] += 1

    def is_text_clear(decision: TextDecision) -> bool:
        return decision.status in {"ACCEPT", "REJECT"} and not decision.needs_image

    image_items = [
        (i, urls[i], identities[i])
        for i, d in enumerate(text_decisions)
        if not is_text_clear(d)
    ]
    image_results = acquire_and_classify_images(image_items, model, image_cache_dir)

    for local_index in range(len(records)):
        row_index = row_indices[local_index]
        url = urls[local_index]
        text_decision = text_decisions[local_index]
        image_checked = False
        image_status = "not_checked_text_clear"
        image_path: Path | None = None
        score: float | None = None
        margin: float | None = None
        top_label = ""

        if is_text_clear(text_decision):
            status = text_decision.status
            garment_type = text_decision.garment_type
            method = "text_rules"
            reason = text_decision.reason
        else:
            image_checked = True
            image_path, image_status, image_decision = image_results[local_index]
            if image_path is None or image_decision is None:
                status = "REVIEW"
                garment_type = "unknown"
                method = "text_rules+image_unavailable"
                reason = f"{text_decision.reason} Image could not be used ({image_status}); retained for review."
                stats["image_failures"] += 1
            else:
                score = image_decision.top_score
                margin = image_decision.score_margin
                top_label = image_decision.top_label
                status = image_decision.status
                garment_type = image_decision.garment_type
                method = "text_rules+marqo_fashion_siglip"
                reason = f"{text_decision.reason} {image_decision.reason}"
                stats[f"image_{status.lower()}"] += 1

        stats[f"final_{status.lower()}"] += 1
        source_rows.append(row_index)
        statuses.append(status)
        garment_types.append(garment_type)
        methods.append(method)
        reasons.append(reason[:2_000])
        scores.append(score)
        margins.append(margin)
        top_labels.append(top_label)
        image_checked_values.append(image_checked)
        image_statuses.append(image_status)
        image_paths.append(str(image_path) if image_path else None)
        image_urls.append(url)

    # Add columns in a stable schema. The original source columns and their Arrow types
    # are preserved rather than re-inferred from Python dictionaries.
    for name, values, dtype in (
        ("classification_source_row", source_rows, pa.int64()),
        ("classification_status", statuses, pa.string()),
        ("clothing_type", garment_types, pa.string()),
        ("classification_method", methods, pa.string()),
        ("classification_reason", reasons, pa.string()),
        ("classification_score", scores, pa.float64()),
        ("classification_margin", margins, pa.float64()),
        ("classification_top_label", top_labels, pa.string()),
        ("classification_image_checked", image_checked_values, pa.bool_()),
        ("classification_image_status", image_statuses, pa.string()),
        ("classification_image_path", image_paths, pa.string()),
        ("classification_image_url", image_urls, pa.string()),
        ("classifier_version", [SCRIPT_VERSION] * len(records), pa.string()),
    ):
        if name in source_table.column_names:
            source_table = source_table.drop([name])
        source_table = source_table.append_column(name, pa.array(values, type=dtype))
    return source_table.cast(output_schema, safe=False)


def save_batch_checkpoint(table: pa.Table, checkpoint_path: Path) -> None:
    """Publish one completed batch checkpoint atomically."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_path.with_suffix(".parquet.tmp")
    pq.write_table(table, temporary, compression="zstd", row_group_size=10_000)
    temporary.replace(checkpoint_path)


def read_manifest(manifest_path: Path) -> dict[str, Any] | None:
    """Read a prior run manifest if one exists."""
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text())


def run_classification(
    input_path: Path,
    output_dir: Path,
    batch_size: int,
    device: str,
    verbose: bool = False,
) -> None:
    """Process the full source Parquet in batches and build final outputs."""
    configure_logging(verbose)
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input Parquet file does not exist: {input_path}")
    if input_path.suffix.lower() != ".parquet":
        raise ValueError(f"Expected a Parquet input file, received: {input_path}")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    work_dir = output_dir / "work"
    batch_dir = work_dir / "batches"
    image_dir = output_dir / "images"
    manifest_path = work_dir / "manifest.json"
    batch_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = pq.ParquetFile(input_path)
    total_rows = parquet_file.metadata.num_rows
    signature = input_signature(input_path)
    manifest = read_manifest(manifest_path)
    if manifest and (
        manifest.get("input_signature") != signature
        or manifest.get("batch_size") != batch_size
    ):
        raise RuntimeError(
            "Existing checkpoints belong to a different input file or batch size. "
            f"Move or delete {work_dir} only if you intentionally want to restart from scratch."
        )
    if not manifest:
        manifest = {
            "script_version": SCRIPT_VERSION,
            "input_signature": signature,
            "input_rows": total_rows,
            "batch_size": batch_size,
            "model_id": DEFAULT_MODEL_ID,
            "created_at": utc_now(),
            "status": "running",
        }
        write_json_atomic(manifest_path, manifest)

    LOGGER.info("Input: %s", input_path)
    LOGGER.info(
        "Rows: %s | batch size: %s | batches: %s",
        f"{total_rows:,}",
        batch_size,
        (total_rows + batch_size - 1) // batch_size,
    )
    LOGGER.info("Output directory: %s", output_dir)
    model: FashionSigLIPClassifier | None = None
    stats: Counter[str] = Counter()
    started = time.monotonic()
    schema = ensure_output_schema(parquet_file.schema_arrow)
    batches_total = (total_rows + batch_size - 1) // batch_size

    for batch_number, batch in enumerate(
        parquet_file.iter_batches(batch_size=batch_size), start=0
    ):
        checkpoint_path = batch_dir / f"batch_{batch_number:06d}.parquet"
        row_offset = batch_number * batch_size
        if checkpoint_path.exists():
            LOGGER.info(
                "Skipping completed checkpoint %s/%s", batch_number + 1, batches_total
            )
            continue

        # Only load the model when the batch actually contains ambiguous rows. We still
        # inspect the text first, so obvious records never trigger model inference.
        rows = batch.to_pylist()
        needs_image = any(
            classify_from_text(row).needs_image
            and bool(first_image_url(row.get("images")))
            for row in rows
        )
        if needs_image and model is None:
            model = FashionSigLIPClassifier(DEFAULT_MODEL_DIR, device_choice=device)
        if model is None:
            # A model instance is needed by the common batch function even when every row
            # in this batch is text-clear. Create no heavyweight model; use a placeholder
            # that is never called because needs_image is false.
            model = _NoInferenceModel()  # type: ignore[assignment]
        table = make_classified_table(
            batch, row_offset, model, schema, image_dir, stats
        )  # type: ignore[arg-type]
        save_batch_checkpoint(table, checkpoint_path)
        LOGGER.info(
            "Completed batch %s/%s (%s rows)",
            batch_number + 1,
            batches_total,
            batch.num_rows,
        )
        # Release the placeholder so a future ambiguous batch can trigger real model load.
        if isinstance(model, _NoInferenceModel):
            model = None  # type: ignore[assignment]

    manifest["status"] = "classification_batches_complete"
    manifest["completed_at"] = utc_now()
    manifest["elapsed_seconds"] = round(time.monotonic() - started, 2)
    write_json_atomic(manifest_path, manifest)
    LOGGER.info("All input batches are checkpointed. Building final Parquet outputs...")
    finalize_outputs(output_dir, verbose=verbose)
    manifest["status"] = "complete"
    manifest["completed_at"] = utc_now()
    write_json_atomic(manifest_path, manifest)
    LOGGER.info(
        "Classification completed in %.1f minutes.", (time.monotonic() - started) / 60
    )


class _NoInferenceModel:
    """Sentinel used for batches that do not require image inference."""

    def classify(self, image_path: Path) -> ImageDecision:
        del image_path
        raise RuntimeError(
            "Internal error: image inference was requested without loading the model."
        )

    def classify_many(self, image_paths: Sequence[Path]) -> list[ImageDecision]:
        del image_paths
        raise RuntimeError(
            "Internal error: image inference was requested without loading the model."
        )


def initialize_review_database(
    db_path: Path, input_path: Path | None = None
) -> sqlite3.Connection:
    """Create the persistent review database and its decision-history tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS review_items (
            source_row_index INTEGER PRIMARY KEY,
            parent_asin TEXT,
            payload_json TEXT NOT NULL,
            image_path TEXT,
            image_url TEXT,
            reason TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS review_decisions (
            source_row_index INTEGER PRIMARY KEY,
            decision TEXT NOT NULL CHECK(decision IN ('ACCEPT', 'REJECT')),
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS review_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_row_index INTEGER NOT NULL,
            previous_decision TEXT,
            new_decision TEXT NOT NULL,
            created_at TEXT NOT NULL,
            undone INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS pipeline_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    if input_path:
        signature = json.dumps(input_signature(input_path.resolve()), sort_keys=True)
        existing = connection.execute(
            "SELECT value FROM pipeline_meta WHERE key='input_signature'"
        ).fetchone()
        if existing and existing["value"] != signature:
            connection.close()
            raise RuntimeError(
                "The review database belongs to a different input file. Use a new output directory "
                "or intentionally archive the old review database before starting over."
            )
        connection.execute(
            "INSERT OR REPLACE INTO pipeline_meta(key, value) VALUES('input_signature', ?)",
            (signature,),
        )
        connection.commit()
    return connection


def rebuild_review_items_from_parquet(
    output_dir: Path, connection: sqlite3.Connection
) -> int:
    """Load review records into SQLite without overwriting prior user decisions."""
    review_path = output_dir / "review_metadata_V2.parquet"
    if not review_path.exists():
        raise FileNotFoundError(
            f"Review queue not found: {review_path}. Run the classify command first."
        )
    parquet_file = pq.ParquetFile(review_path)
    inserted = 0
    for batch in parquet_file.iter_batches(batch_size=1_000):
        for record in batch.to_pylist():
            row_index = int(record["classification_source_row"])
            payload = json.dumps(record, ensure_ascii=False, default=json_default)
            cursor = connection.execute(
                """INSERT OR IGNORE INTO review_items
                   (source_row_index, parent_asin, payload_json, image_path, image_url, reason)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    row_index,
                    normalize_text(record.get("parent_asin")),
                    payload,
                    record.get("classification_image_path"),
                    record.get("classification_image_url")
                    or first_image_url(record.get("images")),
                    normalize_text(record.get("classification_reason")),
                ),
            )
            inserted += max(cursor.rowcount, 0)
        connection.commit()
    LOGGER.info("Review queue synchronized. New records inserted: %s", f"{inserted:,}")
    return inserted


def _write_partitioned_outputs(
    output_dir: Path, apply_manual_decisions: bool = True
) -> dict[str, Any]:
    """Stream batch checkpoints into accepted, rejected, and unresolved Parquet files."""
    batch_dir = output_dir / "work" / "batches"
    checkpoints = sorted(batch_dir.glob("batch_*.parquet"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No batch checkpoints found in {batch_dir}. Run classify first."
        )

    db_path = output_dir / "review_decisions.sqlite3"
    decisions: dict[int, str] = {}
    if apply_manual_decisions and db_path.exists():
        connection = sqlite3.connect(db_path)
        decisions = {
            int(row[0]): str(row[1])
            for row in connection.execute(
                "SELECT source_row_index, decision FROM review_decisions"
            )
        }
        connection.close()

    output_paths = {
        "ACCEPT": output_dir / "raw_metadata_V2.parquet",
        "REJECT": output_dir / "rejected_metadata_V2.parquet",
        "REVIEW": output_dir / "review_metadata_V2.parquet",
    }
    temporary_paths = {
        key: path.with_suffix(".parquet.tmp") for key, path in output_paths.items()
    }
    writers: dict[str, pq.ParquetWriter] = {}
    counts: Counter[str] = Counter()
    schema: pa.Schema | None = None
    try:
        for checkpoint in checkpoints:
            table = pq.read_table(checkpoint)
            if schema is None:
                schema = table.schema
                for status, temp_path in temporary_paths.items():
                    temp_path.parent.mkdir(parents=True, exist_ok=True)
                    writers[status] = pq.ParquetWriter(
                        temp_path, schema, compression="zstd"
                    )
            statuses = table.column("classification_status").to_pylist()
            row_ids = table.column("classification_source_row").to_pylist()
            methods = table.column("classification_method").to_pylist()
            reasons = table.column("classification_reason").to_pylist()
            new_statuses = list(statuses)
            new_methods = list(methods)
            new_reasons = list(reasons)
            for index, row_id in enumerate(row_ids):
                override = decisions.get(int(row_id))
                if override in {"ACCEPT", "REJECT"}:
                    new_statuses[index] = override
                    new_methods[index] = "manual_review"
                    new_reasons[index] = (
                        f"Manual reviewer decision: {override.lower()}."
                    )
            table = table.set_column(
                table.schema.get_field_index("classification_status"),
                "classification_status",
                pa.array(new_statuses, type=pa.string()),
            )
            table = table.set_column(
                table.schema.get_field_index("classification_method"),
                "classification_method",
                pa.array(new_methods, type=pa.string()),
            )
            table = table.set_column(
                table.schema.get_field_index("classification_reason"),
                "classification_reason",
                pa.array(new_reasons, type=pa.string()),
            )
            status_array = table.column("classification_status").to_pylist()
            for status in ("ACCEPT", "REJECT", "REVIEW"):
                mask = pa.array(
                    [value == status for value in status_array], type=pa.bool_()
                )
                subset = table.filter(mask)
                if subset.num_rows:
                    writers[status].write_table(subset)
                    counts[status] += subset.num_rows
        if schema is None:
            raise RuntimeError("No schemas were found in the batch checkpoints.")
    finally:
        for writer in writers.values():
            writer.close()

    # Publish only after all three output files have been written successfully.
    for status, temp_path in temporary_paths.items():
        temp_path.replace(output_paths[status])

    summary = {
        "script_version": SCRIPT_VERSION,
        "generated_at": utc_now(),
        "output_dir": str(output_dir.resolve()),
        "input_rows_processed": sum(counts.values()),
        "accepted_rows": counts["ACCEPT"],
        "rejected_rows": counts["REJECT"],
        "review_rows_remaining": counts["REVIEW"],
        "manual_decisions_applied": len(decisions),
        "model_id": DEFAULT_MODEL_ID,
        "model_score_threshold": MIN_MODEL_SCORE,
        "model_margin_threshold": MIN_MODEL_MARGIN,
        "note": "No manually labeled validation sample was used. Model thresholds are heuristic, not accuracy guarantees.",
        "outputs": {
            key.lower(): str(path.resolve()) for key, path in output_paths.items()
        },
    }
    write_json_atomic(output_dir / "classification_summary.json", summary)
    return summary


def finalize_outputs(output_dir: Path, verbose: bool = False) -> dict[str, Any]:
    """Rebuild final Parquet outputs using automated results plus saved manual decisions."""
    configure_logging(verbose)
    output_dir = output_dir.expanduser().resolve()
    summary = _write_partitioned_outputs(output_dir, apply_manual_decisions=True)
    LOGGER.info(
        "Final outputs: accepted=%s rejected=%s review=%s",
        f"{summary['accepted_rows']:,}",
        f"{summary['rejected_rows']:,}",
        f"{summary['review_rows_remaining']:,}",
    )
    return summary


# ---------------------------------------------------------------------------
# Interactive local review interface
# ---------------------------------------------------------------------------


def _format_review_markdown(
    record: dict[str, Any], item_number: int, pending_count: int
) -> str:
    """Format product metadata and source links for the Gradio review panel."""
    title = html.escape(normalize_text(record.get("title")) or "(no title)")
    asin = html.escape(normalize_text(record.get("parent_asin")) or "(missing)")
    description = html.escape(
        normalize_text(record.get("description"))[:MAX_DESCRIPTION_CHARS]
        or "(no description)"
    )
    features = html.escape(
        normalize_text(record.get("features"))[:1_000] or "(no features)"
    )
    categories = html.escape(
        normalize_text(record.get("categories")) or "(no category path)"
    )
    details = html.escape(
        normalize_text(record.get("details"))[:1_000] or "(no structured details)"
    )
    reason = html.escape(
        normalize_text(record.get("classification_reason")) or "No reason recorded."
    )
    method = html.escape(
        normalize_text(record.get("classification_method")) or "unknown"
    )
    score = record.get("classification_score")
    score_text = (
        f"{float(score):.3f}" if isinstance(score, (float, int)) else "not available"
    )
    row_index = record.get("classification_source_row", "?")
    image_url = normalize_text(
        record.get("classification_image_url")
    ) or first_image_url(record.get("images"))
    image_link = (
        f"[Open source image]({image_url})" if image_url else "No image URL found."
    )
    product_url = source_product_url(record.get("parent_asin"))
    product_link = (
        f"[Open Amazon product page]({product_url})"
        if product_url
        else "No product link available."
    )
    return (
        f"### {title}\n\n"
        f"**Review item:** {item_number} of {pending_count} pending  ·  **Source row:** {row_index}\n\n"
        f"**Parent ASIN:** `{asin}`\n\n"
        f"**Automated decision:** `REVIEW`  ·  **Method:** `{method}`  ·  **Model score:** {score_text}\n\n"
        f"**Why it needs review:** {reason}\n\n"
        f"**Categories:** {categories}\n\n"
        f"**Description:** {description}\n\n"
        f"**Features:** {features}\n\n"
        f"**Details:** {details}\n\n"
        f"{image_link}  ·  {product_link}\n\n"
        "Your choice is saved to the local SQLite decision log immediately. Click **Finalize outputs** when you want the Parquet files rebuilt."
    )


def launch_review_interface(
    output_dir: Path, input_path: Path | None = None, verbose: bool = False
) -> None:
    """Launch the local Gradio review UI with accept, reject, skip, and undo controls."""
    configure_logging(verbose)
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio is not installed. Run: uv add gradio") from exc

    output_dir = output_dir.expanduser().resolve()
    db_path = output_dir / "review_decisions.sqlite3"
    connection = initialize_review_database(db_path, input_path)
    rebuild_review_items_from_parquet(output_dir, connection)
    connection.close()

    def open_connection() -> sqlite3.Connection:
        return initialize_review_database(db_path, input_path)

    def counts_text(connection: sqlite3.Connection) -> str:
        total = int(
            connection.execute("SELECT COUNT(*) FROM review_items").fetchone()[0]
        )
        decided = int(
            connection.execute("SELECT COUNT(*) FROM review_decisions").fetchone()[0]
        )
        accepted = int(
            connection.execute(
                "SELECT COUNT(*) FROM review_decisions WHERE decision='ACCEPT'"
            ).fetchone()[0]
        )
        rejected = int(
            connection.execute(
                "SELECT COUNT(*) FROM review_decisions WHERE decision='REJECT'"
            ).fetchone()[0]
        )
        pending = max(total - decided, 0)
        return f"**Queue:** {pending:,} pending of {total:,}  ·  **Accepted:** {accepted:,}  ·  **Rejected:** {rejected:,}"

    def get_next_record(
        after_id: int | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        conn = open_connection()
        try:
            if after_id is not None:
                row = conn.execute(
                    """SELECT i.* FROM review_items i LEFT JOIN review_decisions d USING(source_row_index)
                       WHERE d.source_row_index IS NULL AND i.source_row_index > ?
                       ORDER BY i.source_row_index LIMIT 1""",
                    (after_id,),
                ).fetchone()
            else:
                row = None
            if row is None:
                row = conn.execute(
                    """SELECT i.* FROM review_items i LEFT JOIN review_decisions d USING(source_row_index)
                       WHERE d.source_row_index IS NULL ORDER BY i.source_row_index LIMIT 1"""
                ).fetchone()
            if row is None:
                return None, counts_text(conn)
            payload = json.loads(row["payload_json"])
            pending = int(
                conn.execute(
                    "SELECT COUNT(*) FROM review_items i LEFT JOIN review_decisions d USING(source_row_index) WHERE d.source_row_index IS NULL"
                ).fetchone()[0]
            )
            total = int(conn.execute("SELECT COUNT(*) FROM review_items").fetchone()[0])
            decided = total - pending
            return (
                payload,
                counts_text(conn)
                + f"\n\nShowing item {decided + 1:,} in the current review progress.",
            )
        finally:
            conn.close()

    def display_record(
        record: dict[str, Any] | None, status_text: str
    ) -> tuple[str | None, str, str, int | None]:
        if record is None:
            return (
                None,
                "### Review queue is empty\n\nAll current review items have a saved accept/reject decision. You can finalize the outputs below.",
                status_text,
                None,
            )
        image_path = record.get("classification_image_path")
        if not image_path or not Path(str(image_path)).is_file():
            image_path = None
        conn = open_connection()
        try:
            pending = int(
                conn.execute(
                    "SELECT COUNT(*) FROM review_items i LEFT JOIN review_decisions d USING(source_row_index) WHERE d.source_row_index IS NULL"
                ).fetchone()[0]
            )
            total = int(conn.execute("SELECT COUNT(*) FROM review_items").fetchone()[0])
            decided = total - pending
        finally:
            conn.close()
        return (
            image_path,
            _format_review_markdown(record, decided + 1, pending),
            status_text,
            int(record["classification_source_row"]),
        )

    def initial_view() -> tuple[str | None, str, str, int | None]:
        record, status_text = get_next_record()
        return display_record(record, status_text)

    def decide_and_advance(
        current_id: int | None, decision: str
    ) -> tuple[str | None, str, str, int | None]:
        if current_id is None:
            return (
                None,
                "### No pending item\n\nThe queue may be empty. Finalize outputs if needed.",
                "No current item.",
                None,
            )
        conn = open_connection()
        try:
            previous_row = conn.execute(
                "SELECT decision FROM review_decisions WHERE source_row_index=?",
                (current_id,),
            ).fetchone()
            previous = previous_row["decision"] if previous_row else None
            conn.execute(
                "INSERT OR REPLACE INTO review_decisions(source_row_index, decision, updated_at) VALUES (?, ?, ?)",
                (current_id, decision, utc_now()),
            )
            conn.execute(
                "INSERT INTO review_events(source_row_index, previous_decision, new_decision, created_at) VALUES (?, ?, ?, ?)",
                (current_id, previous, decision, utc_now()),
            )
            conn.commit()
        finally:
            conn.close()
        record, status_text = get_next_record(after_id=current_id)
        image, markdown, status, new_id = display_record(record, status_text)
        return (
            image,
            markdown,
            f"Saved {decision.lower()} for source row {current_id}.\n\n{status}",
            new_id,
        )

    def skip_current(current_id: int | None) -> tuple[str | None, str, str, int | None]:
        record, status_text = get_next_record(after_id=current_id)
        image, markdown, status, new_id = display_record(record, status_text)
        return (
            image,
            markdown,
            f"Skipped without saving a decision.\n\n{status}",
            new_id,
        )

    def undo_last() -> tuple[str | None, str, str, int | None]:
        conn = open_connection()
        try:
            event = conn.execute(
                "SELECT * FROM review_events WHERE undone=0 ORDER BY event_id DESC LIMIT 1"
            ).fetchone()
            if event is None:
                record, status_text = get_next_record()
                image, markdown, status, new_id = display_record(record, status_text)
                return image, markdown, "Nothing to undo.\n\n" + status, new_id
            row_id = int(event["source_row_index"])
            previous = event["previous_decision"]
            if previous in {"ACCEPT", "REJECT"}:
                conn.execute(
                    "INSERT OR REPLACE INTO review_decisions(source_row_index, decision, updated_at) VALUES (?, ?, ?)",
                    (row_id, previous, utc_now()),
                )
            else:
                conn.execute(
                    "DELETE FROM review_decisions WHERE source_row_index=?", (row_id,)
                )
            conn.execute(
                "UPDATE review_events SET undone=1 WHERE event_id=?",
                (event["event_id"],),
            )
            conn.commit()
            row = conn.execute(
                "SELECT payload_json FROM review_items WHERE source_row_index=?",
                (row_id,),
            ).fetchone()
            record = json.loads(row["payload_json"]) if row else None
            status_text = counts_text(conn)
        finally:
            conn.close()
        image, markdown, status, new_id = display_record(record, status_text)
        return (
            image,
            markdown,
            f"Undid the last saved decision for source row {row_id}.\n\n{status}",
            new_id,
        )

    def finalize_from_ui() -> str:
        summary = finalize_outputs(output_dir, verbose=verbose)
        return (
            "### Outputs rebuilt successfully\n\n"
            f"- Accepted: {summary['accepted_rows']:,}\n"
            f"- Rejected: {summary['rejected_rows']:,}\n"
            f"- Remaining review: {summary['review_rows_remaining']:,}\n\n"
            f"Output directory: `{output_dir}`"
        )

    with gr.Blocks(title="Closet Canvas Metadata Review") as app:
        gr.Markdown(
            "# Closet Canvas · Metadata Classification Review\n"
            "Review uncertain products. Accept and reject decisions are saved locally. "
            "Skip does not save a decision. Undo reverses the most recent saved decision."
        )
        progress = gr.Markdown("Loading review queue…")
        with gr.Row():
            with gr.Column(scale=1):
                product_image = gr.Image(
                    label="Downloaded product image", type="filepath", height=420
                )
            with gr.Column(scale=2):
                product_details = gr.Markdown()
                current_row_id = gr.State(value=None)
        status_output = gr.Markdown()
        with gr.Row():
            accept_button = gr.Button("Yes, accept", variant="primary")
            reject_button = gr.Button("No, reject", variant="stop")
            skip_button = gr.Button("Skip", variant="secondary")
            undo_button = gr.Button("Undo last decision", variant="secondary")
        gr.Markdown(
            "---\n### Publish current decisions\nManual decisions are saved immediately in SQLite. Rebuilding the Parquet outputs scans the checkpoint files, so use this after reviewing a batch or when you are ready to publish the current V2."
        )
        finalize_button = gr.Button("Finalize outputs", variant="primary")
        finalize_status = gr.Markdown()

        app.load(
            initial_view,
            outputs=[product_image, product_details, progress, current_row_id],
        )
        accept_button.click(
            lambda row_id: decide_and_advance(row_id, "ACCEPT"),
            inputs=[current_row_id],
            outputs=[product_image, product_details, status_output, current_row_id],
        )
        reject_button.click(
            lambda row_id: decide_and_advance(row_id, "REJECT"),
            inputs=[current_row_id],
            outputs=[product_image, product_details, status_output, current_row_id],
        )
        skip_button.click(
            skip_current,
            inputs=[current_row_id],
            outputs=[product_image, product_details, status_output, current_row_id],
        )
        undo_button.click(
            undo_last,
            outputs=[product_image, product_details, status_output, current_row_id],
        )
        finalize_button.click(finalize_from_ui, outputs=[finalize_status])

    LOGGER.info(
        "Launching review interface at http://%s:%s",
        REVIEW_SERVER_HOST,
        REVIEW_SERVER_PORT,
    )
    app.launch(
        server_name=REVIEW_SERVER_HOST,
        server_port=REVIEW_SERVER_PORT,
        share=False,
        inbrowser=True,
    )


# ---------------------------------------------------------------------------
# CLI and interactive fallback
# ---------------------------------------------------------------------------


def locate_default_input() -> Path | None:
    """Find a common V1 filename without guessing if several candidates exist."""
    candidates = [
        Path("raw_metadata_V1.parquet"),
        Path("raw_metadata_v1.parquet"),
        Path("raw/metadata/raw_metadata_V1.parquet"),
        Path("raw/metadata/clothing_metadata_v1.parquet"),
        Path("raw/metadata/metadata_v1.parquet"),
    ]
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        LOGGER.warning("Multiple possible V1 inputs were found:")
        for index, candidate in enumerate(existing, start=1):
            LOGGER.warning("  %s. %s", index, candidate)
        return None
    return None


def build_parser() -> argparse.ArgumentParser:
    """Create command-line arguments for classify, review, finalize, and all modes."""
    parser = argparse.ArgumentParser(
        description="Classify Closet Canvas raw metadata, review uncertain products locally, and finalize V2 outputs."
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command")
    for command in ("classify", "all"):
        sub = subparsers.add_parser(
            command, help=f"{command.capitalize()} the V1 Parquet dataset in batches."
        )
        sub.add_argument(
            "--input", type=Path, default=None, help="Path to raw_metadata_V1.parquet."
        )
        sub.add_argument(
            "--output-dir",
            type=Path,
            default=DEFAULT_OUTPUT_DIR,
            help="Directory for outputs and checkpoints.",
        )
        sub.add_argument(
            "--batch-size",
            type=int,
            default=DEFAULT_BATCH_SIZE,
            help=f"Rows per batch (default: {DEFAULT_BATCH_SIZE}).",
        )
        sub.add_argument(
            "--device",
            choices=("auto", "cuda", "cpu"),
            default="auto",
            help="Inference device.",
        )
    review = subparsers.add_parser(
        "review", help="Launch the local Gradio review interface."
    )
    review.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory created by classify.",
    )
    review.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Original input path, used to verify database identity.",
    )
    finalize = subparsers.add_parser(
        "finalize", help="Rebuild accepted/rejected/review Parquet outputs."
    )
    finalize.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory created by classify.",
    )
    return parser


def interactive_fallback() -> argparse.Namespace:
    """Prompt for a command and missing paths when the script is run without arguments."""
    print("\nCloset Canvas raw metadata classifier")
    print("1. Classify V1 dataset")
    print("2. Open interactive review")
    print("3. Finalize outputs")
    choice = input("Choose 1, 2, or 3 [1]: ").strip() or "1"
    output_text = input(f"Output directory [{DEFAULT_OUTPUT_DIR}]: ").strip()
    output_dir = Path(output_text) if output_text else DEFAULT_OUTPUT_DIR
    if choice in {"1", "all"}:
        guessed = locate_default_input()
        default_text = str(guessed) if guessed else ""
        input_text = input(
            f"Path to raw_metadata_V1.parquet{f' [{default_text}]' if default_text else ''}: "
        ).strip()
        input_path = Path(input_text) if input_text else guessed
        if input_path is None:
            raise ValueError(
                "No input file selected. Re-run and provide the exact V1 Parquet path."
            )
        return argparse.Namespace(
            command="classify",
            input=input_path,
            output_dir=output_dir,
            batch_size=DEFAULT_BATCH_SIZE,
            device="auto",
            verbose=False,
        )
    if choice == "2":
        return argparse.Namespace(
            command="review", input=None, output_dir=output_dir, verbose=False
        )
    if choice == "3":
        return argparse.Namespace(
            command="finalize", output_dir=output_dir, verbose=False
        )
    raise ValueError("Invalid selection. Choose 1, 2, or 3.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected pipeline command and return a process exit code."""
    parser = build_parser()
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if not args_list:
        try:
            args = interactive_fallback()
        except (KeyboardInterrupt, EOFError):
            print("Cancelled.")
            return 130
    else:
        args = parser.parse_args(args_list)
        if args.command is None:
            parser.print_help()
            return 2

    configure_logging(getattr(args, "verbose", False))
    try:
        if args.command in {"classify", "all"}:
            input_path = args.input or locate_default_input()
            if input_path is None:
                input_text = input("Path to raw_metadata_V1.parquet: ").strip()
                if not input_text:
                    raise ValueError("An input Parquet path is required.")
                input_path = Path(input_text)
            run_classification(
                input_path, args.output_dir, args.batch_size, args.device, args.verbose
            )
            if args.command == "all":
                launch_review_interface(
                    args.output_dir, input_path=input_path, verbose=args.verbose
                )
        elif args.command == "review":
            launch_review_interface(
                args.output_dir, input_path=args.input, verbose=args.verbose
            )
        elif args.command == "finalize":
            finalize_outputs(args.output_dir, verbose=args.verbose)
        return 0
    except KeyboardInterrupt:
        LOGGER.error(
            "Interrupted by user. Completed checkpoints and saved decisions have been retained."
        )
        return 130
    except Exception as exc:
        LOGGER.exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
