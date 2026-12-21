"""Reproducible per-request random generators.

A generator is derived from (seed, session, decision point, purpose), so a
request gets the same randomness after a process restart. A process-wide
stream would replay or shift when the process restarts.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

PURPOSES = frozenset({"pool", "slate", "display"})


def derive_rng(
    seed: int,
    session_id: str,
    interaction_count: int,
    purpose: str,
) -> np.random.Generator:
    """Return a generator fixed by its inputs and stable across processes."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session_id must be a non-empty string.")

    if (
        isinstance(interaction_count, bool)
        or not isinstance(interaction_count, int)
        or interaction_count < 0
    ):
        raise ValueError("interaction_count must be a non-negative integer.")

    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {sorted(PURPOSES)}.")

    payload = json.dumps(
        [seed, session_id, interaction_count, purpose],
        separators=(",", ":"),
    ).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    return np.random.default_rng(entropy)
