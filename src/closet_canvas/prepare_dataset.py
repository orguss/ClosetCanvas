from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_FILE = DATA_DIR / "cc_sample_data.json"

PROCESSED_DIR = DATA_DIR / "processed"
IMAGE_DIR = DATA_DIR / "images"

OUTPUT_JSON = PROCESSED_DIR / "products.json"
OUTPUT_CSV = PROCESSED_DIR / "products.csv"

REQUEST_TIMEOUT = 20
DOWNLOAD_IMAGES = True


def clean_text(value: Any) -> str:
    """Convert arbitrary nested values into clean text."""

    if value is None:
        return ""

    if isinstance(value, str):
        return " ".join(value.split())

    if isinstance(value, list):
        return " ".join(
            clean_text(item)
            for item in value
            if clean_text(item)
        )

    if isinstance(value, dict):
        parts = []

        for key, item in value.items():
            key_text = clean_text(key)
            value_text = clean_text(item)

            if key_text and value_text:
                parts.append(f"{key_text}: {value_text}")
            elif value_text:
                parts.append(value_text)
            elif key_text:
                parts.append(key_text)

        return " ".join(parts)

    return " ".join(str(value).split())


def get_department(product: dict) -> str:
    """Extract a useful department label."""

    details = product.get("details") or {}

    if isinstance(details, dict):
        department = details.get("Department")

        if department:
            return clean_text(department).lower()

    categories = product.get("categories") or []

    known_departments = {
        "women",
        "men",
        "girls",
        "boys",
        "baby",
        "unisex",
    }

    for category in categories:
        category_text = clean_text(category).lower()

        if category_text in known_departments:
            return category_text

    return ""


def get_image_url(product: dict) -> str | None:
    """
    Select the best available product image.

    Preference:
        1. MAIN image
        2. hi_res
        3. large
        4. thumb
    """

    images = product.get("images") or []

    if not isinstance(images, list):
        return None

    valid_images = [
        image
        for image in images
        if isinstance(image, dict)
    ]

    if not valid_images:
        return None

    main_image = next(
        (
            image
            for image in valid_images
            if image.get("variant") == "MAIN"
        ),
        valid_images[0],
    )

    for key in ("hi_res", "large", "thumb"):
        url = main_image.get(key)

        if isinstance(url, str) and url.strip():
            return url.strip()

    return None


def download_image(url: str, output_path: Path) -> bool:
    """Download and validate an image."""

    try:
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": "Mozilla/5.0",
            },
        )

        response.raise_for_status()

        image = Image.open(
            BytesIO(response.content)
        ).convert("RGB")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        image.save(
            output_path,
            format="JPEG",
            quality=95,
        )

        return True

    except Exception as exc:
        print(
            f"Image download failed.\n"
            f"URL: {url}\n"
            f"Error: {exc}"
        )

        return False


def load_products(path: Path) -> list[dict]:
    """Load the raw product dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "The raw dataset must contain a JSON list."
        )

    return data


def process_product(
    product: dict,
    index: int,
) -> dict | None:
    """Normalize one raw Amazon product."""

    if not isinstance(product, dict):
        return None

    product_id = (
        product.get("parent_asin")
        or product.get("asin")
    )

    if not product_id:
        print(
            f"Skipping product {index}: "
            "missing parent_asin/asin."
        )
        return None

    product_id = str(product_id).strip()

    title = clean_text(
        product.get("title")
    )

    if not title:
        print(
            f"Skipping product {product_id}: "
            "missing title."
        )
        return None

    features = product.get("features") or []
    description = product.get("description") or []
    categories = product.get("categories") or []

    if not isinstance(features, list):
        features = [features]

    if not isinstance(description, list):
        description = [description]

    if not isinstance(categories, list):
        categories = [categories]

    features = [
        clean_text(item)
        for item in features
        if clean_text(item)
    ]

    description = [
        clean_text(item)
        for item in description
        if clean_text(item)
    ]

    categories = [
        clean_text(item)
        for item in categories
        if clean_text(item)
    ]

    store = clean_text(
        product.get("store")
    )

    department = get_department(product)

    image_url = get_image_url(product)

    image_path = None

    if image_url and DOWNLOAD_IMAGES:
        image_file = IMAGE_DIR / f"{product_id}.jpg"

        if not image_file.exists():
            download_image(
                image_url,
                image_file,
            )

        if image_file.exists():
            image_path = str(
                image_file.relative_to(
                    PROJECT_ROOT
                )
            )

    text_parts = [
        f"Title: {title}",
    ]

    if store:
        text_parts.append(
            f"Brand: {store}"
        )

    if department:
        text_parts.append(
            f"Department: {department}"
        )

    if categories:
        text_parts.append(
            "Categories: "
            + " ".join(categories)
        )

    if description:
        text_parts.append(
            "Description: "
            + " ".join(description)
        )

    if features:
        text_parts.append(
            "Features: "
            + " ".join(features)
        )

    combined_text = " ".join(text_parts)

    return {
        "product_id": product_id,
        "title": title,
        "store": store,
        "brand": store,
        "department": department,
        "main_category": clean_text(
            product.get("main_category")
        ),
        "categories": categories,
        "description": description,
        "features": features,
        "price": product.get("price"),
        "average_rating": product.get(
            "average_rating"
        ),
        "rating_number": product.get(
            "rating_number"
        ),
        "image_url": image_url,
        "image_path": image_path,
        "combined_text": combined_text,
    }


def validate_product_ids(
    products: list[dict],
) -> None:
    """Ensure product IDs are unique."""

    product_ids = [
        str(product["product_id"])
        for product in products
    ]

    seen = set()
    duplicates = set()

    for product_id in product_ids:
        if product_id in seen:
            duplicates.add(product_id)

        seen.add(product_id)

    if duplicates:
        examples = sorted(duplicates)[:10]

        raise ValueError(
            "Duplicate product IDs detected. "
            f"Examples: {examples}"
        )


def save_products(
    products: list[dict],
) -> None:
    """Save processed JSON and CSV."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            products,
            file,
            indent=2,
            ensure_ascii=False,
        )

    rows = []

    for product in products:
        row = product.copy()

        row["categories"] = " | ".join(
            product["categories"]
        )

        row["description"] = " | ".join(
            product["description"]
        )

        row["features"] = " | ".join(
            product["features"]
        )

        rows.append(row)

    if not rows:
        return

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print("=" * 70)
    print("CLOSET CANVAS")
    print("DATA PREPARATION")
    print("=" * 70)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input:        {RAW_FILE}")

    products = load_products(RAW_FILE)

    print(
        f"Raw products: {len(products):,}"
    )

    processed = []

    for index, product in enumerate(
        tqdm(
            products,
            desc="Processing products",
        )
    ):
        result = process_product(
            product,
            index,
        )

        if result is not None:
            processed.append(result)

    validate_product_ids(processed)

    save_products(processed)

    images_available = sum(
        bool(product.get("image_path"))
        for product in processed
    )

    print()
    print("=" * 70)
    print("DATA PREPARATION COMPLETE")
    print("=" * 70)
    print(f"Input products:       {len(products):,}")
    print(f"Valid products:       {len(processed):,}")
    print(f"Local images:         {images_available:,}")
    print(
        f"Missing local images: "
        f"{len(processed) - images_available:,}"
    )
    print(f"Products JSON:        {OUTPUT_JSON}")
    print(f"Products CSV:         {OUTPUT_CSV}")
    print(f"Images directory:     {IMAGE_DIR}")


if __name__ == "__main__":
    main()