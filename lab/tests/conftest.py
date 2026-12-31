"""The lab's app on the tiny fixture catalog."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from closet_lab.web import create_app
from closet_pipeline.catalog_load import save_products
from closet_site.recommendation import RecommenderSettings

FIXTURE = Path(__file__).resolve().parents[2] / "shared/tests/fixtures/catalog_tiny"


@pytest.fixture
def lab_app(database, postgres_url, tmp_path, monkeypatch) -> FastAPI:
    images = tmp_path / "images"
    images.mkdir()
    for product_id in json.loads((FIXTURE / "product_ids.json").read_text()):
        (images / f"{product_id}.jpg").write_bytes(b"a photo")
    save_products(database, FIXTURE, images)
    monkeypatch.setenv("CC_DATABASE_URL", postgres_url)
    return create_app(
        RecommenderSettings(image_dir=images, ui_dist_dir=tmp_path / "no-ui")
    )


@pytest.fixture
def client(lab_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(lab_app) as started:
        yield started
