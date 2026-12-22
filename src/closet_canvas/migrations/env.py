"""Alembic environment. ``migrate()`` passes a connection; the alembic CLI opens its own."""

from alembic import context

# Imported to register their tables on the metadata.
import closet_canvas.catalog  # noqa: F401
import closet_canvas.recommendation  # noqa: F401
from closet_canvas.platform import DatabaseSettings, connect, metadata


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
