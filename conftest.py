import os
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine, event, make_url, text

from closet_shared.catalog.product_catalog import ProductCatalog
from closet_shared.db import connect, metadata, migrate, products

# The sizing settings (closet_pipeline.sizing.application.settings) are built at import,
# so these are set before any test imports them: tests never read a developer's .env
# or a shell-exported HF_TOKEN.
os.environ["APP_ENV_FILE"] = ""
os.environ["HF_TOKEN"] = "unit-test-placeholder"


@pytest.fixture
def product_ids() -> list[str]:
    """Return an ordered collection of test product IDs."""
    return ["B000000001", "B000000002", "B000000003", "B000000004"]


@pytest.fixture
def metadata_records() -> list[dict]:
    """Return metadata records corresponding to the test products."""
    return [
        {
            "parent_asin": "B000000001",
            "title": "Men's black shirt",
            "department": "Men",
            "main_category": "Clothing",
            "images": {
                "hi_res": "https://example.com/black-shirt-hi.jpg",
                "large": "https://example.com/black-shirt-large.jpg",
                "thumb": "https://example.com/black-shirt-thumb.jpg",
            },
        },
        {
            "parent_asin": "B000000002",
            "title": "Women's blue shirt",
            "department": "Women",
            "main_category": "Clothing",
            "images": [
                {
                    "hi_res": "https://example.com/blue-shirt-hi.jpg",
                    "large": "https://example.com/blue-shirt-large.jpg",
                }
            ],
        },
        {
            "parent_asin": "B000000003",
            "title": "Men's black trousers",
            "department": "Men",
            "main_category": "Clothing",
            "images": None,
        },
        {
            "parent_asin": "B000000004",
            "title": "Women's red dress",
            "department": "Women",
            "main_category": "Clothing",
            "images": {
                "large": "https://example.com/red-dress-large.jpg",
            },
        },
    ]


@pytest.fixture
def embeddings() -> np.ndarray:
    """Return a deterministic embedding matrix with four dimensions."""
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def catalog(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> ProductCatalog:
    """Return a catalog using the shared test data."""
    return ProductCatalog(
        embeddings=embeddings,
        product_ids=product_ids,
        metadata_records=metadata_records,
    )


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    """TEST_DATABASE_URL, or a throwaway server started from the Postgres on PATH."""
    if url := os.environ.get("TEST_DATABASE_URL"):
        # Tests empty every table, so the name has to say the database is disposable.
        assert (make_url(url).database or "").endswith("_test"), (
            "TEST_DATABASE_URL must name a database ending in _test"
        )
        yield url
        return

    with tempfile.TemporaryDirectory(prefix="cc-pg-") as directory:
        data = Path(directory) / "data"
        subprocess.run(
            ["initdb", "-D", data, "-U", "postgres", "-A", "trust", "--no-sync"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        options = f"-k {directory} -c listen_addresses='' -c fsync=off"
        log = Path(directory) / "log"
        subprocess.run(
            ["pg_ctl", "-D", data, "-o", options, "-l", log, "-w", "start"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        try:
            yield f"postgresql://postgres@/postgres?host={directory}"
        finally:
            subprocess.run(
                ["pg_ctl", "-D", data, "-m", "immediate", "-w", "stop"],
                check=True,
                stdout=subprocess.DEVNULL,
            )


@pytest.fixture(scope="session")
def _migrated(postgres_url: str) -> Iterator[Engine]:
    engine = connect(postgres_url)
    migrate(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def database(_migrated: Engine) -> Engine:
    """A migrated database with every table empty."""
    tables = ", ".join(table.name for table in metadata.sorted_tables)
    with _migrated.begin() as connection:
        connection.execute(text(f"TRUNCATE {tables}"))
    return _migrated


@pytest.fixture
def stock(database: Engine) -> Callable[[Iterable[str]], None]:
    """Insert bare product rows, which stored slates must refer to."""

    def insert_products(product_ids: Iterable[str]) -> None:
        rows = [
            {
                "product_id": product_id,
                "title": product_id,
                "categories": [],
                "embedding": b"",
                "embedding_model": "test",
                "active": True,
            }
            for product_id in product_ids
        ]
        with database.begin() as connection:
            connection.execute(products.insert(), rows)

    return insert_products


@pytest.fixture
def database_as(
    database: Engine, postgres_url: str
) -> Iterator[Callable[[str], Engine]]:
    """Connect to the test database with only a role's privileges."""
    engines = []

    def connect_as(role: str) -> Engine:
        engine = connect(postgres_url)

        @event.listens_for(engine, "connect")
        def set_role(connection, _record) -> None:
            connection.execute(f"SET ROLE {role}")
            connection.commit()

        engines.append(engine)
        return engine

    yield connect_as
    for engine in engines:
        engine.dispose()
