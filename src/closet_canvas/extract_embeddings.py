from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "products.json"
)

EMBEDDING_DIR = (
    PROJECT_ROOT
    / "embeddings"
)

IMAGE_OUTPUT = (
    EMBEDDING_DIR
    / "image_embeddings.npy"
)

TEXT_OUTPUT = (
    EMBEDDING_DIR
    / "text_embeddings.npy"
)

PRODUCT_IDS_OUTPUT = (
    EMBEDDING_DIR
    / "product_ids.json"
)

MODEL_NAME = (
    "google/siglip2-base-patch16-224"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 16


def load_products() -> list[dict]:
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"Could not find:\n{PROCESSED_FILE}\n\n"
            "Run prepare_dataset first."
        )

    with PROCESSED_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        products = json.load(file)

    if not isinstance(products, list):
        raise ValueError(
            "products.json must contain a list."
        )

    return products


def load_model():
    print(
        f"Loading model: {MODEL_NAME}"
    )

    print(
        f"Device: {DEVICE}"
    )

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    model = model.to(DEVICE)
    model.eval()

    return processor, model


def extract_features(output) -> torch.Tensor:
    """Convert Hugging Face output into a feature tensor."""

    if isinstance(
        output,
        torch.Tensor,
    ):
        return output

    if hasattr(
        output,
        "pooler_output",
    ):
        pooler_output = output.pooler_output

        if pooler_output is not None:
            return pooler_output

    if hasattr(
        output,
        "last_hidden_state",
    ):
        hidden = output.last_hidden_state

        if hidden.ndim == 3:
            return hidden.mean(dim=1)

        return hidden

    if isinstance(
        output,
        tuple,
    ):
        for value in output:
            if isinstance(
                value,
                torch.Tensor,
            ):
                if value.ndim == 3:
                    return value.mean(dim=1)

                return value

    raise TypeError(
        "Unable to extract embeddings from "
        f"model output of type {type(output)}"
    )


@torch.no_grad()
def get_image_embeddings(
    images: list[Image.Image],
    processor,
    model,
) -> np.ndarray:

    inputs = processor(
        images=images,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    output = model.get_image_features(
        **inputs
    )

    features = extract_features(
        output
    )

    features = F.normalize(
        features.float(),
        p=2,
        dim=-1,
    )

    return features.cpu().numpy()


@torch.no_grad()
def get_text_embeddings(
    texts: list[str],
    processor,
    model,
) -> np.ndarray:

    inputs = processor(
        text=texts,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    output = model.get_text_features(
        **inputs
    )

    features = extract_features(
        output
    )

    features = F.normalize(
        features.float(),
        p=2,
        dim=-1,
    )

    return features.cpu().numpy()


def resolve_image_path(
    product: dict,
) -> Path | None:
    """Resolve the local image path."""

    image_path = product.get(
        "image_path"
    )

    if not image_path:
        return None

    path = Path(image_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        return None

    return path


def load_image(
    product: dict,
) -> Image.Image | None:

    image_path = resolve_image_path(
        product
    )

    if image_path is None:
        return None

    try:
        return Image.open(
            image_path
        ).convert("RGB")

    except Exception:
        return None


def validate_product_ids(
    products: list[dict],
) -> None:

    ids = [
        str(product["product_id"])
        for product in products
    ]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate product IDs found in products.json."
        )


def main() -> None:
    print("=" * 70)
    print("CLOSET CANVAS")
    print("EMBEDDING EXTRACTION")
    print("=" * 70)

    EMBEDDING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    products = load_products()

    validate_product_ids(products)

    print(
        f"Products: {len(products):,}"
    )

    processor, model = load_model()

    image_batches = []
    text_batches = []
    product_ids = []

    missing_images = 0
    failed_image_batches = 0

    for start in tqdm(
        range(
            0,
            len(products),
            BATCH_SIZE,
        ),
        desc="Embedding products",
    ):
        batch_products = products[
            start:start + BATCH_SIZE
        ]

        texts = []

        for product in batch_products:
            text = product.get(
                "combined_text"
            ) or product.get(
                "title",
                "",
            )

            texts.append(
                str(text)
            )

        batch_text_embeddings = (
            get_text_embeddings(
                texts,
                processor,
                model,
            )
        )

        image_dimension = (
            batch_text_embeddings.shape[1]
        )

        batch_image_embeddings = np.zeros(
            (
                len(batch_products),
                image_dimension,
            ),
            dtype=np.float32,
        )

        batch_images = []
        valid_positions = []

        for position, product in enumerate(
            batch_products
        ):
            image = load_image(
                product
            )

            if image is None:
                missing_images += 1
                continue

            batch_images.append(image)
            valid_positions.append(position)

        if batch_images:
            try:
                valid_embeddings = (
                    get_image_embeddings(
                        batch_images,
                        processor,
                        model,
                    )
                )

                if valid_embeddings.shape[1] != image_dimension:
                    raise ValueError(
                        "Image and text embedding "
                        "dimensions do not match."
                    )

                for position, embedding in zip(
                    valid_positions,
                    valid_embeddings,
                ):
                    batch_image_embeddings[
                        position
                    ] = embedding

            except Exception as exc:
                failed_image_batches += 1

                print(
                    f"\nImage batch failed: {exc}"
                )

        image_batches.append(
            batch_image_embeddings
        )

        text_batches.append(
            batch_text_embeddings
        )

        product_ids.extend(
            str(product["product_id"])
            for product in batch_products
        )

    image_embeddings = np.concatenate(
        image_batches,
        axis=0,
    ).astype(
        np.float32
    )

    text_embeddings = np.concatenate(
        text_batches,
        axis=0,
    ).astype(
        np.float32
    )

    if not (
        len(product_ids)
        == len(products)
        == len(image_embeddings)
        == len(text_embeddings)
    ):
        raise ValueError(
            "Product and embedding counts are inconsistent."
        )

    np.save(
        IMAGE_OUTPUT,
        image_embeddings,
    )

    np.save(
        TEXT_OUTPUT,
        text_embeddings,
    )

    with PRODUCT_IDS_OUTPUT.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            product_ids,
            file,
            indent=2,
        )

    print()
    print("=" * 70)
    print("EMBEDDING EXTRACTION COMPLETE")
    print("=" * 70)

    print(
        f"Products:             {len(products):,}"
    )

    print(
        f"Image embeddings:     {image_embeddings.shape}"
    )

    print(
        f"Text embeddings:      {text_embeddings.shape}"
    )

    print(
        f"Missing images:       {missing_images:,}"
    )

    print(
        f"Failed image batches: {failed_image_batches:,}"
    )

    print()
    print(f"Saved: {IMAGE_OUTPUT}")
    print(f"Saved: {TEXT_OUTPUT}")
    print(f"Saved: {PRODUCT_IDS_OUTPUT}")


if __name__ == "__main__":
    main()