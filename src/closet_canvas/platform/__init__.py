"""Infrastructure every feature area uses: structured logging and the database."""

from closet_canvas.platform.adapters.database import (
    DatabaseSettings,
    alembic_config,
    connect,
    metadata,
    migrate,
)
from closet_canvas.platform.adapters.structured_logging import (
    configure_logging,
    get_logger,
)

__all__ = [
    "DatabaseSettings",
    "alembic_config",
    "configure_logging",
    "connect",
    "get_logger",
    "metadata",
    "migrate",
]
