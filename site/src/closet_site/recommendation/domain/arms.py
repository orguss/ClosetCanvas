"""Arm assignment for the pilot: learned recommender or random baseline.

Assignment uses HMAC-SHA256 keyed by a per-server-run salt. The salt lives only in
memory, so assignments cannot be recomputed from the logs after a restart.
"""

from __future__ import annotations

import hashlib
import hmac

LEARNED = "learned"
RANDOM = "random"
ARM_MODES = frozenset({LEARNED, "ab"})


def assign_arm(session_id: str, salt: bytes, mode: str) -> str:
    """Return the arm for a session.

    ``learned`` serves only the learned arm. ``ab`` splits sessions 50/50 between
    the learned and random arms.
    """
    if mode not in ARM_MODES:
        raise ValueError(f"arm mode must be one of {sorted(ARM_MODES)}.")

    if mode == LEARNED:
        return LEARNED

    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session_id must be a non-empty string.")

    digest = hmac.new(salt, session_id.encode("utf-8"), hashlib.sha256).digest()
    return LEARNED if digest[0] % 2 == 0 else RANDOM


MODEL_ORDER = "model"
RANDOM_ORDER = "random"
DISPLAY_ORDER_MODES = frozenset({MODEL_ORDER, RANDOM_ORDER, "ab"})


def assign_display_order(session_id: str, salt: bytes, mode: str) -> str:
    """Return how a session's slate is displayed: model rank order or shuffled.

    ``model`` shows the policy's rank order. ``random`` shows a seeded shuffle of the
    same products; the logged slate keeps the model order. ``ab`` splits sessions 50/50.
    The key differs from arm assignment, so the two splits are independent.
    """
    if mode not in DISPLAY_ORDER_MODES:
        raise ValueError(
            f"display order mode must be one of {sorted(DISPLAY_ORDER_MODES)}."
        )

    if mode != "ab":
        return mode

    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session_id must be a non-empty string.")

    digest = hmac.new(
        salt, b"display:" + session_id.encode("utf-8"), hashlib.sha256
    ).digest()
    return MODEL_ORDER if digest[0] % 2 == 0 else RANDOM_ORDER
