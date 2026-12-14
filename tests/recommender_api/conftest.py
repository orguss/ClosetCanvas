"""Build the recommender API on a tiny catalog, with dependency overrides."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.recommender_routes import get_service
from app.recommender_main import create_app
from app.recommender_settings import RecommenderSettings
from app.services.recommender_service import RecommenderService
from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import PolicyConfig, SlateConfig
from closet_canvas.sim.harness import build_recommender_from_configs

SIZE = 12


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
def service(tmp_path) -> RecommenderService:
    catalog = _catalog()
    recommender = build_recommender_from_configs(
        catalog,
        tmp_path / "store",
        policy_config=PolicyConfig(name="linucb"),
        slate_config=SlateConfig(size=5, candidate_pool_size=SIZE),
        seed=0,
    )
    return RecommenderService(
        catalog=catalog,
        recommender=recommender,
        image_dir=tmp_path / "no-images",
        seed=0,
    )


@pytest.fixture
def client(service) -> TestClient:
    settings = RecommenderSettings(storage_dir="/unused", image_dir="/unused-images")
    app = create_app(settings)
    app.dependency_overrides[get_service] = lambda: service
    return TestClient(app)
