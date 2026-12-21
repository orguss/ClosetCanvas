"""Infrastructure every feature area uses: structured logging."""

from closet_canvas.platform.adapters.structured_logging import (
    configure_logging,
    get_logger,
)

__all__ = ["configure_logging", "get_logger"]
