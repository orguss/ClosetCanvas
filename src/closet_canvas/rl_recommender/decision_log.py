"""Anonymized evaluation log for the pilot.

Each ranked round is one JSON line in ``rounds.jsonl``. A stop is one line of
the same file, with ``record_type`` set to ``stop``. Surveys go to
``surveys.jsonl`` and carry no session identifier.

Session identifiers are replaced by an HMAC keyed with a per-run salt. The salt
is held in memory and never written to disk, so the hashes cannot be recomputed
from the logs or linked across server runs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROUNDS_FILE = "rounds.jsonl"
SURVEYS_FILE = "surveys.jsonl"
MIN_SALT_BYTES = 16
SURVEY_SCORES = frozenset({1, 2, 3, 4, 5})


class EvaluationLog:
    """Append-only JSON Lines writer. Thread-safe within one process."""

    def __init__(self, directory: Path, salt: bytes) -> None:
        if not isinstance(salt, bytes) or len(salt) < MIN_SALT_BYTES:
            raise ValueError(f"salt must be at least {MIN_SALT_BYTES} bytes.")

        self.directory = Path(directory)
        self._salt = salt
        self._lock = threading.Lock()

    def session_hash(self, session_id: str) -> str:
        """Return the keyed, truncated hash that stands in for a session ID."""
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string.")

        digest = hmac.new(self._salt, session_id.encode("utf-8"), hashlib.sha256)
        return digest.hexdigest()[:32]

    def append_round(
        self,
        *,
        session_id: str,
        arm: str,
        policy_name: str,
        policy_version: str,
        round_number: int,
        displayed_product_ids: Sequence[str],
        ranked_product_ids: Sequence[str],
        predicted_scores: Sequence[float],
        no_change: bool,
        pool_size: int,
        repeat_count: int,
        preference: Sequence[float] | np.ndarray,
        stop_reason: str | None,
        timestamp: str,
        display_order: str = "model",
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Append one ranked round. Returns the record written.

        ``display_order`` is how the slate was shown (model or random). ``temperature``
        is the softmax temperature the slate was drawn at: 0 for an argmax slate (the
        first of a session), None for the random arm's uniform draw.
        """
        record = {
            "record_type": "round",
            "session_hash": self.session_hash(session_id),
            "arm": arm,
            "policy_name": policy_name,
            "policy_version": policy_version,
            "round": round_number,
            "displayed_product_ids": list(displayed_product_ids),
            "ranked_product_ids": list(ranked_product_ids),
            "predicted_scores": [float(score) for score in predicted_scores],
            "no_change": bool(no_change),
            "pool_size": pool_size,
            "repeat_count": repeat_count,
            "preference_hash": self.preference_hash(preference),
            "stop_reason": stop_reason,
            "display_order": display_order,
            "temperature": temperature,
            "timestamp": timestamp,
        }
        self._append(ROUNDS_FILE, record)
        return record

    def append_stop(
        self,
        *,
        session_id: str,
        arm: str,
        rounds: int,
        reason: str,
        timestamp: str,
    ) -> dict[str, Any]:
        """Append the stop event for a session."""
        record = {
            "record_type": "stop",
            "session_hash": self.session_hash(session_id),
            "arm": arm,
            "rounds": rounds,
            "reason": reason,
            "timestamp": timestamp,
        }
        self._append(ROUNDS_FILE, record)
        return record

    def append_survey(self, *, score: int, arm: str, timestamp: str) -> dict[str, Any]:
        """Append a survey answer. It has no session identifier by design."""
        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or score not in SURVEY_SCORES
        ):
            raise ValueError("survey score must be an integer from 1 to 5.")

        record = {"score": score, "arm": arm, "timestamp": timestamp}
        self._append(SURVEYS_FILE, record)
        return record

    @staticmethod
    def preference_hash(preference: Sequence[float] | np.ndarray) -> str:
        """Hash the preference vector so a round can be tied to a model state."""
        values = np.asarray(preference, dtype=np.float64)
        return hashlib.sha256(values.tobytes()).hexdigest()[:16]

    def _append(self, filename: str, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True)

        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            fd = os.open(
                self.directory / filename,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                os.write(fd, (line + "\n").encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
