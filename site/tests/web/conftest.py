"""Build the recommender API on a tiny catalog and a real database."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from closet_shared.catalog import load_products
from closet_shared.db import products
from closet_site.recommendation.adapters.http import get_service
from closet_site.recommendation.adapters.postgres import PostgresSessions
from closet_site.recommendation.application.recommender_service import (
    RecommenderService,
)
from closet_site.recommendation.application.settings import RecommenderSettings
from closet_site.web import create_app

SIZE = 120
SALT = b"t" * 32


@pytest.fixture
def settings(tmp_path) -> RecommenderSettings:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for index in range(SIZE):
        (image_dir / f"B{index:09d}.jpg").touch()
    return RecommenderSettings(
        image_dir=image_dir,
        ui_dist_dir=tmp_path / "no-ui",
        candidate_pool_size=SIZE,
        slate_size=5,
        seed=0,
    )


@pytest.fixture
def stocked(database):
    """The database holding SIZE products, half Men and half Women."""
    vectors = np.random.default_rng(0).normal(size=(SIZE, 8)).astype("<f4")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    rows = [
        {
            "product_id": f"B{index:09d}",
            "title": f"Item {index}",
            "department": "Men" if index % 2 == 0 else "Women",
            "clothing_type": "shirt" if index % 3 else "dress",
            "categories": [],
            "embedding": vector.tobytes(),
            "embedding_model": "test",
            "active": True,
        }
        for index, vector in enumerate(vectors)
    ]
    with database.begin() as connection:
        connection.execute(products.insert(), rows)
    return database


@pytest.fixture
def start_service(settings, stocked, database_as):
    """Start a service on the stored data, with the site's database privileges."""
    engine = database_as("closet_site")

    def start() -> RecommenderService:
        return RecommenderService(
            catalog=load_products(engine),
            settings=settings,
            sessions=PostgresSessions(engine),
            salt=SALT,
        )

    return start


@pytest.fixture
def service(start_service) -> RecommenderService:
    return start_service()


@pytest.fixture
def client(service, settings) -> TestClient:
    app = create_app(settings)
    app.dependency_overrides[get_service] = lambda: service
    return TestClient(app)
