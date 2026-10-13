"""Create readable two-dimensional plots from stored product embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_embedding_records(input_path: str | Path) -> list[dict[str, Any]]:
    """Load records containing embeddings from a JSON-lines output file."""
    records: list[dict[str, Any]] = []
    with Path(input_path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {input_path}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected an object on line {line_number} of {input_path}"
                )
            embedding = record.get("embedding")
            if isinstance(embedding, list) and embedding:
                records.append(record)
    if not records:
        raise ValueError(f"No records with embeddings found in {input_path}")
    return records


def _pca_coordinates(records: list[dict[str, Any]]) -> np.ndarray:
    """Project vectors onto their first two principal components."""
    if len({len(record["embedding"]) for record in records}) != 1:
        raise ValueError("All embeddings must have the same dimensions")
    try:
        vectors = np.asarray([record["embedding"] for record in records], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All embeddings must be numeric vectors") from exc
    if vectors.ndim != 2 or vectors.shape[1] < 1:
        raise ValueError("Embeddings must be non-empty vectors of equal length")

    centered = vectors - vectors.mean(axis=0)
    if len(records) == 1:
        return np.zeros((1, 2))
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ components[:2].T
    if coordinates.shape[1] == 1:
        coordinates = np.column_stack((coordinates[:, 0], np.zeros(len(records))))
    return coordinates


def _label(record: dict[str, Any]) -> str:
    title = record.get("title") or record.get("name") or record.get("parent_asin")
    return str(title or "Unknown item")


def _category(record: dict[str, Any]) -> str:
    category = record.get("main_category") or record.get("categories")
    if isinstance(category, list):
        return str(category[0]) if category else "Uncategorized"
    return str(category or "Uncategorized")


def create_embedding_graph(
    input_path: str | Path,
    output_path: str | Path,
    *,
    max_labels: int = 100,
    title: str = "ClosetCanvas product embedding map",
) -> Path:
    """Create a readable PCA scatter plot and return its output path."""
    if max_labels < 0:
        raise ValueError(f"max_labels must be >= 0, got {max_labels}")

    records = load_embedding_records(input_path)
    return create_embedding_graph_from_records(
        records,
        output_path,
        max_labels=max_labels,
        title=title,
    )


def create_embedding_graph_from_records(
    records: list[dict[str, Any]],
    output_path: str | Path,
    *,
    max_labels: int = 100,
    title: str = "ClosetCanvas product embedding map",
) -> Path:
    """Create a graph directly from in-memory pipeline results."""
    if max_labels < 0:
        raise ValueError(f"max_labels must be >= 0, got {max_labels}")
    if not records:
        raise ValueError("No records with embeddings found")

    coordinates = _pca_coordinates(records)
    categories = [_category(record) for record in records]
    unique_categories = sorted(set(categories))
    palette = plt.get_cmap("tab20", max(len(unique_categories), 1))
    colors = {
        category: palette(index)
        for index, category in enumerate(unique_categories)
    }

    figure, axis = plt.subplots(figsize=(14, 10), constrained_layout=True)
    for category in unique_categories:
        indexes = [index for index, value in enumerate(categories) if value == category]
        axis.scatter(
            coordinates[indexes, 0],
            coordinates[indexes, 1],
            label=category,
            color=colors[category],
            alpha=0.82,
            edgecolors="white",
            linewidths=0.6,
            s=75,
        )

    for index, record in enumerate(records[:max_labels]):
        axis.annotate(
            _label(record)[:60],
            (coordinates[index, 0], coordinates[index, 1]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            alpha=0.9,
        )

    axis.set_title(f"{title} ({len(records)} products)")
    axis.set_xlabel("PCA component 1")
    axis.set_ylabel("PCA component 2")
    axis.grid(True, alpha=0.22)
    if len(unique_categories) <= 20:
        axis.legend(title="Category", loc="best", fontsize=8)
    if len(records) > max_labels:
        axis.text(
            0.01,
            0.01,
            f"Labels shown: {max_labels}/{len(records)}",
            transform=axis.transAxes,
            fontsize=8,
            alpha=0.7,
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output
