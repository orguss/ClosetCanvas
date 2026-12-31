"""The migrations build the tables the code declares."""

from alembic import command
from sqlalchemy import Engine, inspect

from closet_canvas.platform import alembic_config


def test_migrated_schema_matches_the_declared_tables(database: Engine) -> None:
    config = alembic_config()
    with database.begin() as connection:
        config.attributes["connection"] = connection
        # Raises when autogenerate would add an operation.
        command.check(config)


def test_downgrade_removes_every_table(database: Engine) -> None:
    config = alembic_config()
    with database.connect() as connection, connection.begin() as transaction:
        config.attributes["connection"] = connection
        command.downgrade(config, "base")
        left = inspect(connection).get_table_names()
        transaction.rollback()

    assert left == ["alembic_version"]
