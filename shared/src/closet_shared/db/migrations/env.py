"""Alembic environment. ``migrate()`` passes a connection; the alembic CLI opens its own."""

from alembic import context

from closet_shared.db import DatabaseSettings, connect, metadata


def run(connection) -> None:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


connection = context.config.attributes.get("connection")
if connection is not None:
    run(connection)
else:
    with connect(DatabaseSettings().database_url).connect() as own_connection:
        run(own_connection)
