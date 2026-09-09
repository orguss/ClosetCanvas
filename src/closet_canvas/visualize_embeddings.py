from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.manifold import TSNE


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_FILE = (
    PROJECT_ROOT
    / "embeddings"
    / "combined_embeddings.npy"
)

PRODUCT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "products.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "embeddings"
    / "tsne_visualization.png"
)


def main():

    embeddings = np.load(
        EMBEDDING_FILE
    )

    with PRODUCT_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:

        products = json.load(f)

    print(
        f"Loaded {len(embeddings)} embeddings."
    )

    # t-SNE can become slow on a very large
    # dataset. Your 1,000 products are fine.

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        random_state=42,
        init="pca",
        learning_rate="auto",
    )

    reduced = tsne.fit_transform(
        embeddings
    )

    plt.figure(
        figsize=(12, 9)
    )

    departments = [
        product.get(
            "department",
            "unknown",
        )
        or "unknown"
        for product in products
    ]

    unique_departments = sorted(
        set(departments)
    )

    colors = plt.cm.tab10(
        np.linspace(
            0,
            1,
            len(unique_departments),
        )
    )

    for color, department in zip(
        colors,
        unique_departments,
    ):

        mask = np.array(
            [
                d == department
                for d in departments
            ]
        )

        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            s=20,
            alpha=0.7,
            color=color,
            label=department,
        )

    plt.title(
        "Closet Canvas Product Embeddings"
    )

    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")

    plt.legend(
        fontsize=8,
        loc="best",
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_FILE,
        dpi=200,
    )

    plt.show()

    print(
        f"Saved visualization to:\n"
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
