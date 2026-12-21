"""Build the recommender API on a tiny in-memory catalog, with dependency overrides."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.recommender_main import create_app
from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.recommendation.adapters.evaluation_log import EvaluationLog
from closet_canvas.recommendation.adapters.http import get_service
from closet_canvas.recommendation.application.recommender_service import (
    RecommenderService,
)
from closet_canvas.recommendation.application.settings import RecommenderSettings

SIZE = 120
SALT = b"t" * 32


def _catalog() -> ProductCatalog:
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(SIZE, 8)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    product_ids = [f"B{index:09d}" for index in range(SIZE)]
    metadata = [
        {
            "parent_asin": product_id,
            "title": f"Item {index}",
            "department": "Men" if index % 2 == 0 else "Women",
            "clothing_type": "shirt" if index % 3 else "dress",
            "main_image_url": f"https://example.com/{index}.jpg",
        }
        for index, product_id in enumerate(product_ids)
    ]
    return ProductCatalog(
        embeddings=embeddings,
        product_ids=product_ids,
        metadata_records=metadata,
    )


@pytest.fixture
def settings(tmp_path) -> RecommenderSettings:
    return RecommenderSettings(
        session_dir=tmp_path / "sessions",
        evaluation_dir=tmp_path / "evaluation",
        image_dir=tmp_path / "no-images",
        ui_dist_dir=tmp_path / "no-ui",
        candidate_pool_size=SIZE,
        slate_size=5,
        seed=0,
    )


@pytest.fixture
def service(settings) -> RecommenderService:
    instance = RecommenderService(
        catalog=_catalog(),
        settings=settings,
        evaluation=EvaluationLog(settings.evaluation_dir, salt=SALT),
        arm_salt=SALT,
    )
    instance.clear_sessions()
    return instance


@pytest.fixture
def client(service, settings) -> TestClient:
    app = create_app(settings)
    app.dependency_overrides[get_service] = lambda: service
    return TestClient(app)
