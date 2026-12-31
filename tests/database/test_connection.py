"""What a database error reveals."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DataError

from closet_canvas.platform import connect


def test_database_error_does_not_quote_the_statement_values(postgres_url) -> None:
    engine = connect(postgres_url)

    with (
        engine.connect() as connection,
        pytest.raises(DataError, match="division by zero") as failed,
    ):
        connection.execute(
            text("SELECT 1 / 0 WHERE CAST(:value AS text) IS NOT NULL"),
            {"value": "a-session-id"},
        )

    engine.dispose()
    assert "a-session-id" not in str(failed.value)
