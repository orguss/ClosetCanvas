from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INTERACTION_DIR = (
    PROJECT_ROOT
    / "data"
    / "interactions"
)

INTERACTION_FILE = (
    INTERACTION_DIR
    / "sessions.jsonl"
)


class InteractionLogger:
    """Append-only JSONL interaction logger."""

    def __init__(
        self,
        output_path: Path = INTERACTION_FILE,
    ) -> None:

        self.output_path = Path(
            output_path
        )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    @staticmethod
    def create_session_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def timestamp() -> str:
        return datetime.now(
            timezone.utc
        ).isoformat()

    def log_round(
        self,
        session_id: str,
        round_number: int,
        shown_product_ids: list[str],
        ranking: list[str],
        recommendation_product_ids: list[str],
        ranking_scores: dict[str, float] | None = None,
        preference_update_norm: float | None = None,
    ) -> None:

        record: dict[str, Any] = {
            "session_id": str(
                session_id
            ),
            "round": int(
                round_number
            ),
            "shown_product_ids": [
                str(product_id)
                for product_id
                in shown_product_ids
            ],
            "ranking": [
                str(product_id)
                for product_id in ranking
            ],
            "recommendation_product_ids": [
                str(product_id)
                for product_id
                in recommendation_product_ids
            ],
            "timestamp": self.timestamp(),
        }

        if ranking_scores is not None:
            record[
                "ranking_scores"
            ] = {
                str(key): float(value)
                for key, value
                in ranking_scores.items()
            }

        if preference_update_norm is not None:
            record[
                "preference_update_norm"
            ] = float(
                preference_update_norm
            )

        with self.output_path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )