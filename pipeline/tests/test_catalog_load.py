"""Loading a catalog directory into Postgres and reading it back."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine

from closet_pipeline import catalog_load
from closet_pipeline.catalog_files import load_catalog
from closet_pipeline.catalog_load import save_products
from closet_shared.catalog import load_products

FIXTURE = Path(__file__).resolve().parents[2] / "shared/tests/fixtures/catalog_tiny"
IDS = json.loads((FIXTURE / "product_ids.json").read_text())
PHOTO = b"a photo"


@pytest.fixture
def pipeline_db(database_as) -> Engine:
    return database_as("closet_pipeline")


@pytest.fixture
def images(tmp_path: Path) -> Path:
    directory = tmp_path / "images"
    directory.mkdir()
    for product_id in IDS:
        (directory / f"{product_id}.jpg").write_bytes(PHOTO)
    return directory


@pytest.fixture
def catalog_dir(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "catalog"))


def _active(engine: Engine) -> set[str]:
    catalog = load_products(engine)
    return {pid for pid in catalog.product_ids if catalog.get_metadata(pid)["active"]}


def test_products_and_embeddings_round_trip(pipeline_db: Engine, images: Path) -> None:
    report = save_products(pipeline_db, FIXTURE, images)

    source, stored = load_catalog(FIXTURE), load_products(pipeline_db)
    assert (report.active, report.without_photo, report.retired) == (120, 0, 0)
    assert sorted(stored.product_ids) == sorted(source.product_ids)
    assert np.array_equal(stored.get_embeddings(IDS), source.get_embeddings(IDS))
    assert stored.get_metadata(IDS[0])["title"] == source.get_metadata(IDS[0])["title"]


def test_product_without_a_photo_is_left_out(pipeline_db: Engine, images: Path) -> None:
    (images / f"{IDS[0]}.jpg").unlink()

    report = save_products(pipeline_db, FIXTURE, images)

    assert report.without_photo == 1
    assert IDS[0] not in load_products(pipeline_db)


def test_placeholder_picture_does_not_count_as_a_photo(
    pipeline_db: Engine, images: Path, monkeypatch
) -> None:
    placeholder = b"no image available"
    monkeypatch.setattr(
        catalog_load,
        "PLACEHOLDER_PHOTO_SHA256",
        "c98147da09bf06934e45c989bd2148dde85a81d41ef3b3b4b018f0482f183cca",
    )
    (images / f"{IDS[0]}.jpg").write_bytes(placeholder)

    save_products(pipeline_db, FIXTURE, images)

    assert IDS[0] not in load_products(pipeline_db)


def test_product_missing_from_a_reload_is_kept_inactive(
    pipeline_db: Engine, images: Path
) -> None:
    save_products(pipeline_db, FIXTURE, images)
    (images / f"{IDS[0]}.jpg").unlink()

    report = save_products(pipeline_db, FIXTURE, images)

    assert report.retired == 1
    assert IDS[0] in load_products(pipeline_db)
    assert _active(pipeline_db) == set(IDS[1:])


def test_returning_product_becomes_active_again(
    pipeline_db: Engine, images: Path
) -> None:
    photo = images / f"{IDS[0]}.jpg"
    save_products(pipeline_db, FIXTURE, images)
    photo.unlink()
    save_products(pipeline_db, FIXTURE, images)
    photo.write_bytes(PHOTO)

    save_products(pipeline_db, FIXTURE, images)

    assert _active(pipeline_db) == set(IDS)


def test_catalog_from_another_embedding_model_is_refused(
    pipeline_db: Engine, images: Path, catalog_dir: Path
) -> None:
    save_products(pipeline_db, FIXTURE, images)
    (catalog_dir / "manifest.json").write_text('{"model_id": "other", "snapshot": "1"}')

    with pytest.raises(ValueError, match="saved tastes do not carry over"):
        save_products(pipeline_db, catalog_dir, images)

    assert _active(pipeline_db) == set(IDS)


def test_failed_load_changes_nothing(
    pipeline_db: Engine, images: Path, monkeypatch
) -> None:
    save_products(pipeline_db, FIXTURE, images)
    (images / f"{IDS[0]}.jpg").unlink()

    def fail(*_args, **_kwargs):
        raise RuntimeError("the insert failed")

    monkeypatch.setattr(catalog_load, "insert", fail)
    with pytest.raises(RuntimeError, match="the insert failed"):
        save_products(pipeline_db, FIXTURE, images)

    assert _active(pipeline_db) == set(IDS)


def test_empty_database_names_the_command_that_fills_it(pipeline_db: Engine) -> None:
    with pytest.raises(RuntimeError, match="load-catalog"):
        load_products(pipeline_db)
