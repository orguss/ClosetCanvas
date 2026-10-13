import json

import numpy as np
import pytest

from app.services.embedding_graph import create_embedding_graph


def test_create_embedding_graph_writes_png(tmp_path):
    input_path = tmp_path / "results.jsonl"
    input_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "parent_asin": f"A{index}",
                    "title": f"Item {index}",
                    "main_category": "Jackets" if index < 2 else "Shirts",
                    "embedding": vector,
                }
            )
            for index, vector in enumerate(
                ([1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 1.0, 0.0])
            )
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "graphs" / "embedding-map.png"

    result = create_embedding_graph(input_path, output_path)

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_create_embedding_graph_rejects_inconsistent_dimensions(tmp_path):
    input_path = tmp_path / "results.jsonl"
    input_path.write_text(
        json.dumps({"embedding": [1.0, 0.0]})
        + "\n"
        + json.dumps({"embedding": [0.0, 1.0, 0.0]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="same dimensions"):
        create_embedding_graph(input_path, tmp_path / "map.png")


def test_embedding_graph_pca_is_two_dimensional():
    from app.services.embedding_graph import _pca_coordinates

    coordinates = _pca_coordinates(
        [{"embedding": vector} for vector in np.eye(3, dtype=float)]
    )

    assert coordinates.shape == (3, 2)
