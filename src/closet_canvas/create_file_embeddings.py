from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = (
    PROJECT_ROOT
    / "embeddings"
)

IMAGE_FILE = (
    EMBEDDING_DIR
    / "image_embeddings.npy"
)

TEXT_FILE = (
    EMBEDDING_DIR
    / "text_embeddings.npy"
)

PRODUCT_IDS_FILE = (
    EMBEDDING_DIR
    / "product_ids.json"
)

OUTPUT_FILE = (
    EMBEDDING_DIR
    / "combined_embeddings.npy"
)

IMAGE_WEIGHT = 0.5
TEXT_WEIGHT = 0.5


def normalize_rows(
    embeddings: np.ndarray,
) -> np.ndarray:
    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    return embeddings / np.clip(
        norms,
        1e-12,
        None,
    )


def main() -> None:
    print("=" * 70)
    print("CLOSET CANVAS")
    print("COMBINING IMAGE + TEXT EMBEDDINGS")
    print("=" * 70)

    if not IMAGE_FILE.exists():
        raise FileNotFoundError(
            f"Missing:\n{IMAGE_FILE}\n\n"
            "Run extract_embeddings first."
        )

    if not TEXT_FILE.exists():
        raise FileNotFoundError(
            f"Missing:\n{TEXT_FILE}\n\n"
            "Run extract_embeddings first."
        )

    if not PRODUCT_IDS_FILE.exists():
        raise FileNotFoundError(
            f"Missing:\n{PRODUCT_IDS_FILE}\n\n"
            "Run extract_embeddings first."
        )

    image_embeddings = np.load(
        IMAGE_FILE
    ).astype(
        np.float32
    )

    text_embeddings = np.load(
        TEXT_FILE
    ).astype(
        np.float32
    )

    with PRODUCT_IDS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        product_ids = json.load(file)

    if image_embeddings.ndim != 2:
        raise ValueError(
            "Image embeddings must be a 2D matrix."
        )

    if text_embeddings.ndim != 2:
        raise ValueError(
            "Text embeddings must be a 2D matrix."
        )

    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError(
            "Image and text embeddings have "
            f"incompatible shapes: "
            f"{image_embeddings.shape} vs "
            f"{text_embeddings.shape}"
        )

    if len(product_ids) != image_embeddings.shape[0]:
        raise ValueError(
            "Product ID count does not match "
            "embedding count."
        )

    weight_sum = (
        IMAGE_WEIGHT
        + TEXT_WEIGHT
    )

    if weight_sum <= 0:
        raise ValueError(
            "Embedding weights must have a positive sum."
        )

    image_weight = (
        IMAGE_WEIGHT / weight_sum
    )

    text_weight = (
        TEXT_WEIGHT / weight_sum
    )

    combined = (
        image_weight * image_embeddings
        + text_weight * text_embeddings
    )

    combined = normalize_rows(
        combined
    ).astype(
        np.float32
    )

    np.save(
        OUTPUT_FILE,
        combined,
    )

    print()
    print("=" * 70)
    print("COMBINED EMBEDDINGS CREATED")
    print("=" * 70)

    print(
        f"Image weight: {image_weight:.3f}"
    )

    print(
        f"Text weight:  {text_weight:.3f}"
    )

    print(
        f"Shape:        {combined.shape}"
    )

    print(
        f"Saved:        {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()