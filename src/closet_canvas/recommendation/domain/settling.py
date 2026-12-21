"""Stop rule for one recommendation session.

A slate is "no change" when the submitted ranking equals the displayed order.
The session settles after ``NO_CHANGE_TO_SETTLE`` consecutive "no change"
slates. It stops when the user presses Stop or after ``ROUND_CAP`` rankings.
Settling does not stop the session: the user can keep ranking.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

NO_CHANGE_TO_SETTLE = 2
ROUND_CAP = 30

USER_STOP = "user_stop"
ROUND_CAP_STOP = "round_cap"


def is_no_change(
    displayed_product_ids: Sequence[str],
    ranked_product_ids: Sequence[str],
) -> bool:
    """Return True when the ranking keeps the displayed order."""
    return tuple(displayed_product_ids) == tuple(ranked_product_ids)


@dataclass(frozen=True, slots=True)
class SessionProgress:
    """Server-side progress through the stop rule."""

    rounds: int = 0
    consecutive_no_change: int = 0
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        if self.rounds < 0 or self.consecutive_no_change < 0:
            raise ValueError("progress counters must be non-negative")

        if self.consecutive_no_change > self.rounds:
            raise ValueError("consecutive_no_change cannot exceed rounds")

        if self.stop_reason not in (None, USER_STOP, ROUND_CAP_STOP):
            raise ValueError("unknown stop_reason")

    @property
    def state(self) -> str:
        """Return ``stopped``, ``settled`` or ``active``."""
        if self.stop_reason is not None:
            return "stopped"

        if self.consecutive_no_change >= NO_CHANGE_TO_SETTLE:
            return "settled"

        return "active"

    def record_ranking(self, no_change: bool) -> SessionProgress:
        """Return the progress after one ranked slate."""
        if self.stop_reason is not None:
            raise ValueError("session is stopped")

        rounds = self.rounds + 1
        consecutive = self.consecutive_no_change + 1 if no_change else 0
        reason = ROUND_CAP_STOP if rounds >= ROUND_CAP else None

        return replace(
            self,
            rounds=rounds,
            consecutive_no_change=consecutive,
            stop_reason=reason,
        )

    def stop(self, reason: str = USER_STOP) -> SessionProgress:
        """Return the progress after the user presses Stop."""
        if self.stop_reason is not None:
            raise ValueError("session is already stopped")

        return replace(self, stop_reason=reason)
