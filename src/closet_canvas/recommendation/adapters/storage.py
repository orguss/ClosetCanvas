"""Persistent storage for recommender states and interaction records."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from closet_canvas.kernel import validate_path
from closet_canvas.recommendation.domain.types import (
    Interaction,
    PolicyDecision,
    RankingFeedback,
    RecommendationItem,
    RecommendationSlate,
    UserPreferenceState,
)

SCHEMA_VERSION = 2
# Version 1 records (no prior) are still read; they load with prior=None.
READABLE_SCHEMA_VERSIONS = (1, 2)
PREFERENCES_RECORD_TYPE = "preferences"
RECOMMENDATIONS_RECORD_TYPE = "recommendations"
INTERACTIONS_RECORD_TYPE = "interactions"
POLICIES_RECORD_TYPE = "policies"
FEEDBACKS_RECORD_TYPE = "feedbacks"
VALID_RECORD_TYPES = frozenset(
    {
        PREFERENCES_RECORD_TYPE,
        RECOMMENDATIONS_RECORD_TYPE,
        INTERACTIONS_RECORD_TYPE,
        POLICIES_RECORD_TYPE,
        FEEDBACKS_RECORD_TYPE,
    }
)


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Configure persistent recommender storage."""

    directory: Path = Path("data/rl_recommender")

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "directory",
            validate_path(self.directory, "directory"),
        )


def _policy_identifier(policy_name: str, policy_version: str) -> str:
    return f"{policy_name}:{policy_version}"


class JsonStorage:
    """Persist recommender states and interaction records as JSON."""

    def __init__(self, config: StorageConfig | None = None) -> None:
        self.config = config or StorageConfig()
        self.directory = Path(self.config.directory)

    def record_path(
        self,
        record_type: str,
        identifier: str,
    ) -> Path:
        """Return a deterministic path for a stored record."""

        if record_type not in VALID_RECORD_TYPES:
            raise ValueError("Unsupported record type.")

        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("identifier must be a non-empty string.")

        identifier_hash = hashlib.sha256(identifier.encode("utf-8")).hexdigest()

        return self.directory / record_type / f"{identifier_hash}.json"

    @contextmanager
    def feedback_claim(
        self,
        user_id: str,
        recommendation_id: str,
        policy_name: str,
        policy_version: str,
    ) -> Iterator[None]:
        """Acquire exclusive user, recommendation, and policy locks."""

        preference_path = self.record_path(
            PREFERENCES_RECORD_TYPE,
            user_id,
        )

        feedback_path = self.record_path(
            FEEDBACKS_RECORD_TYPE,
            recommendation_id,
        )

        policy_identifier = _policy_identifier(policy_name, policy_version)
        policy_path = self.record_path(
            POLICIES_RECORD_TYPE,
            policy_identifier,
        )

        lock_directory = feedback_path.parent / ".locks"
        lock_directory.mkdir(parents=True, exist_ok=True)

        lock_paths = sorted(
            [
                lock_directory / f"user-{preference_path.stem}.lock",
                lock_directory / f"recommendation-{feedback_path.stem}.lock",
                lock_directory / f"policy-{policy_path.stem}.lock",
            ],
            key=str,
        )

        with ExitStack() as stack:
            for lock_path in lock_paths:
                lock_file = stack.enter_context(lock_path.open("a", encoding="utf-8"))

                try:
                    fcntl.flock(
                        lock_file.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB,
                    )
                except BlockingIOError:
                    raise ValueError(
                        "Feedback is already being processed for this "
                        "user, recommendation, or policy."
                    ) from None

                stack.callback(
                    fcntl.flock,
                    lock_file.fileno(),
                    fcntl.LOCK_UN,
                )

            yield

    def normalize_json_value(self, value: Any) -> Any:
        """Convert supported Python and NumPy values into JSON values."""

        if value is None or isinstance(value, (str, bool, int)):
            return value

        if isinstance(value, float):
            if not np.isfinite(value):
                raise ValueError("JSON values must contain finite numbers.")
            return value

        if isinstance(value, np.ndarray):
            return self.normalize_json_value(value.tolist())

        if isinstance(value, np.generic):
            return self.normalize_json_value(value.item())

        if isinstance(value, Mapping):
            normalized = {}

            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("JSON object keys must be strings.")

                normalized[key] = self.normalize_json_value(item)

            return normalized

        if isinstance(value, (list, tuple)):
            return [self.normalize_json_value(item) for item in value]

        raise TypeError(f"Unsupported JSON value type: {type(value).__name__}.")

    def write_record(
        self,
        path: Path,
        record_type: str,
        data: Mapping[str, Any],
    ) -> None:
        """Write a JSON record atomically."""

        normalized_data = self.normalize_json_value(data)

        record = {
            "schema_version": SCHEMA_VERSION,
            "record_type": record_type,
            "data": normalized_data,
        }

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                json.dump(
                    record,
                    temporary_file,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=2,
                )

                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, path)

        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

            raise

    def restore_record_files(
        self,
        snapshots: Mapping[Path, bytes | None],
    ) -> None:
        """Restore files to their contents before a failed operation."""

        for path, contents in snapshots.items():
            if contents is None:
                path.unlink(missing_ok=True)
                continue

            path.parent.mkdir(parents=True, exist_ok=True)

            temporary_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    temporary_file.write(contents)
                    temporary_file.flush()
                    os.fsync(temporary_file.fileno())

                os.replace(temporary_path, path)

            except Exception:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

                raise

    def read_record(
        self,
        path: Path,
        expected_record_type: str,
    ) -> dict[str, Any] | None:
        """Read and validate a stored JSON record."""

        if not path.exists():
            return None

        try:
            with path.open("r", encoding="utf-8") as file:
                record = json.load(file)

        except json.JSONDecodeError as error:
            raise ValueError(f"Stored record contains invalid JSON: {path}.") from error

        if not isinstance(record, dict):
            raise ValueError("Stored record must be a JSON object.")

        if record.get("schema_version") not in READABLE_SCHEMA_VERSIONS:
            raise ValueError("Unsupported storage schema version.")

        if record.get("record_type") != expected_record_type:
            raise ValueError("Stored record type does not match.")

        data = record.get("data")

        if not isinstance(data, dict):
            raise ValueError("Stored record data must be a JSON object.")

        return data

    def parse_timestamp(self, value: Any) -> datetime:
        """Parse a timezone-aware ISO 8601 timestamp."""

        if not isinstance(value, str):
            raise ValueError("Stored timestamp must be a string.")

        try:
            timestamp = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError("Stored timestamp is invalid.") from error

        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Stored timestamp must be timezone-aware.")

        return timestamp

    def save_preference_state(
        self,
        state: UserPreferenceState,
    ) -> None:
        """Persist a user's preference state."""

        if not isinstance(state, UserPreferenceState):
            raise TypeError("state must be a UserPreferenceState.")

        path = self.record_path(PREFERENCES_RECORD_TYPE, state.user_id)

        data = {
            "user_id": state.user_id,
            "preference": state.preference,
            "interaction_count": state.interaction_count,
            "updated_at": state.updated_at.isoformat(),
            "prior": None if state.prior is None else list(state.prior),
        }

        self.write_record(path, "preference_state", data)

    def load_preference_state(
        self,
        user_id: str,
    ) -> UserPreferenceState | None:
        """Load a user's preference state."""

        path = self.record_path(PREFERENCES_RECORD_TYPE, user_id)
        data = self.read_record(path, "preference_state")

        if data is None:
            return None

        if data.get("user_id") != user_id:
            raise ValueError("Stored user identifier does not match.")

        preference = data.get("preference")

        if not isinstance(preference, list):
            raise ValueError("Stored preference must be a list.")

        prior = data.get("prior")

        if prior is not None and not isinstance(prior, list):
            raise ValueError("Stored prior must be a list or null.")

        return UserPreferenceState(
            user_id=data["user_id"],
            preference=tuple(preference),
            interaction_count=data["interaction_count"],
            updated_at=self.parse_timestamp(data["updated_at"]),
            prior=None if prior is None else tuple(prior),
        )

    def save_recommendation_slate(
        self,
        slate: RecommendationSlate,
    ) -> None:
        """Persist a recommendation slate."""

        if not isinstance(slate, RecommendationSlate):
            raise TypeError("slate must be a RecommendationSlate.")

        path = self.record_path(
            RECOMMENDATIONS_RECORD_TYPE,
            slate.recommendation_id,
        )

        data = {
            "recommendation_id": slate.recommendation_id,
            "user_id": slate.user_id,
            "items": [
                {
                    "product_id": item.product_id,
                    "position": item.position,
                }
                for item in slate.items
            ],
            "policy_name": slate.policy_name,
            "policy_version": slate.policy_version,
            "decisions": [
                {
                    "product_id": decision.product_id,
                    "position": decision.position,
                    "expected_reward": decision.expected_reward,
                    "uncertainty": decision.uncertainty,
                    "selection_probability": (decision.selection_probability),
                }
                for decision in slate.decisions
            ],
            "created_at": slate.created_at.isoformat(),
            "decision_state": (
                None
                if slate.decision_state is None
                else {
                    "user_id": slate.decision_state.user_id,
                    "preference": list(slate.decision_state.preference),
                    "prior": (
                        None
                        if slate.decision_state.prior is None
                        else list(slate.decision_state.prior)
                    ),
                    "interaction_count": slate.decision_state.interaction_count,
                    "updated_at": slate.decision_state.updated_at.isoformat(),
                }
            ),
            "candidate_product_ids": list(slate.candidate_product_ids),
            "propensity": slate.propensity,
            "temperature": slate.temperature,
        }

        self.write_record(path, "recommendation_slate", data)

    def load_recommendation_slate(
        self,
        recommendation_id: str,
    ) -> RecommendationSlate | None:
        """Load a recommendation slate."""

        path = self.record_path(
            RECOMMENDATIONS_RECORD_TYPE,
            recommendation_id,
        )

        data = self.read_record(path, "recommendation_slate")

        if data is None:
            return None

        if data.get("recommendation_id") != recommendation_id:
            raise ValueError("Stored recommendation identifier does not match.")

        items_data = data.get("items")
        decisions_data = data.get("decisions")

        if not isinstance(items_data, list):
            raise ValueError("Stored recommendation items must be a list.")

        if not isinstance(decisions_data, list):
            raise ValueError("Stored policy decisions must be a list.")

        items = tuple(
            RecommendationItem(
                product_id=item["product_id"],
                position=item["position"],
            )
            for item in items_data
        )

        decisions = tuple(
            PolicyDecision(
                product_id=decision["product_id"],
                position=decision["position"],
                expected_reward=decision["expected_reward"],
                uncertainty=decision["uncertainty"],
                selection_probability=decision["selection_probability"],
            )
            for decision in decisions_data
        )

        decision_state_data = data.get("decision_state")
        decision_state = None

        if decision_state_data is not None:
            if not isinstance(decision_state_data, dict):
                raise ValueError("Stored decision_state must be an object.")

            decision_prior = decision_state_data.get("prior")
            decision_state = UserPreferenceState(
                user_id=decision_state_data["user_id"],
                preference=tuple(decision_state_data["preference"]),
                interaction_count=decision_state_data["interaction_count"],
                updated_at=self.parse_timestamp(decision_state_data["updated_at"]),
                prior=None if decision_prior is None else tuple(decision_prior),
            )

        return RecommendationSlate(
            recommendation_id=data["recommendation_id"],
            user_id=data["user_id"],
            items=items,
            policy_name=data["policy_name"],
            policy_version=data["policy_version"],
            decisions=decisions,
            created_at=self.parse_timestamp(data["created_at"]),
            decision_state=decision_state,
            candidate_product_ids=tuple(data.get("candidate_product_ids", [])),
            propensity=data.get("propensity"),
            temperature=data.get("temperature"),
        )

    def save_slate(self, slate: RecommendationSlate, interaction: Interaction) -> None:
        self.save_recommendation_slate(slate)
        self.save_interaction(interaction)

    def save_interaction(
        self,
        interaction: Interaction,
    ) -> None:
        """Persist a recommendation interaction."""

        if not isinstance(interaction, Interaction):
            raise TypeError("interaction must be an Interaction.")

        path = self.record_path(
            INTERACTIONS_RECORD_TYPE,
            interaction.recommendation_id,
        )

        data = {
            "recommendation_id": interaction.recommendation_id,
            "user_id": interaction.user_id,
            "displayed_product_ids": (interaction.displayed_product_ids),
            "policy_name": interaction.policy_name,
            "policy_version": interaction.policy_version,
            "displayed_at": interaction.displayed_at.isoformat(),
        }

        self.write_record(path, "interaction", data)

    def load_interaction(
        self,
        recommendation_id: str,
    ) -> Interaction | None:
        """Load an interaction by recommendation identifier."""

        path = self.record_path(
            INTERACTIONS_RECORD_TYPE,
            recommendation_id,
        )

        data = self.read_record(path, "interaction")

        if data is None:
            return None

        if data.get("recommendation_id") != recommendation_id:
            raise ValueError("Stored recommendation identifier does not match.")

        return self._interaction_from_data(data)

    def _interaction_from_data(self, data: Mapping[str, Any]) -> Interaction:
        """Build an Interaction from a validated stored record."""
        displayed_product_ids = data.get("displayed_product_ids")

        if not isinstance(displayed_product_ids, list):
            raise ValueError("Stored displayed product identifiers must be a list.")

        return Interaction(
            recommendation_id=data["recommendation_id"],
            user_id=data["user_id"],
            displayed_product_ids=tuple(displayed_product_ids),
            policy_name=data["policy_name"],
            policy_version=data["policy_version"],
            displayed_at=self.parse_timestamp(data["displayed_at"]),
        )

    def save_feedback(
        self,
        feedback: RankingFeedback,
    ) -> None:
        """Persist a user's original ranking feedback."""

        if not isinstance(feedback, RankingFeedback):
            raise TypeError("feedback must be a RankingFeedback.")

        path = self.record_path(
            FEEDBACKS_RECORD_TYPE,
            feedback.recommendation_id,
        )

        data = {
            "recommendation_id": feedback.recommendation_id,
            "user_id": feedback.user_id,
            "ranked_product_ids": feedback.ranked_product_ids,
            "submitted_at": feedback.submitted_at.isoformat(),
        }

        self.write_record(path, "ranking_feedback", data)

    def save_feedback_update(
        self,
        feedback: RankingFeedback,
        preference_state: UserPreferenceState,
        policy_name: str,
        policy_version: str,
        policy_state: Mapping[str, Any],
    ) -> None:
        """Persist feedback and learning updates with rollback on failure."""

        if not isinstance(feedback, RankingFeedback):
            raise TypeError("feedback must be a RankingFeedback.")

        if not isinstance(preference_state, UserPreferenceState):
            raise TypeError("preference_state must be a UserPreferenceState.")

        feedback_path = self.record_path(
            FEEDBACKS_RECORD_TYPE,
            feedback.recommendation_id,
        )

        preference_path = self.record_path(
            PREFERENCES_RECORD_TYPE,
            preference_state.user_id,
        )

        policy_identifier = _policy_identifier(policy_name, policy_version)
        policy_path = self.record_path(
            POLICIES_RECORD_TYPE,
            policy_identifier,
        )

        paths = (
            feedback_path,
            preference_path,
            policy_path,
        )

        snapshots = {
            path: path.read_bytes() if path.exists() else None for path in paths
        }

        try:
            self.save_preference_state(preference_state)

            self.save_policy_state(
                policy_name=policy_name,
                policy_version=policy_version,
                state=policy_state,
            )

            self.save_feedback(feedback)

        except Exception as original_error:
            try:
                self.restore_record_files(snapshots)
            except Exception as rollback_error:
                raise RuntimeError(
                    "Feedback persistence failed and rollback was "
                    "unsuccessful. Manual storage recovery may be required."
                ) from rollback_error

            raise original_error

    def load_feedback(
        self,
        recommendation_id: str,
    ) -> RankingFeedback | None:
        """Load submitted ranking feedback by recommendation identifier."""

        path = self.record_path(
            FEEDBACKS_RECORD_TYPE,
            recommendation_id,
        )

        data = self.read_record(path, "ranking_feedback")

        if data is None:
            return None

        if data.get("recommendation_id") != recommendation_id:
            raise ValueError("Stored recommendation identifier does not match.")

        ranked_product_ids = data.get("ranked_product_ids")

        if not isinstance(ranked_product_ids, list):
            raise ValueError("Stored ranked product identifiers must be a list.")

        return RankingFeedback(
            recommendation_id=data["recommendation_id"],
            user_id=data["user_id"],
            ranked_product_ids=tuple(ranked_product_ids),
            submitted_at=self.parse_timestamp(data["submitted_at"]),
        )

    def list_interactions(
        self,
        user_id: str | None = None,
    ) -> tuple[Interaction, ...]:
        """List stored interactions, optionally filtered by user."""

        interaction_directory = self.directory / INTERACTIONS_RECORD_TYPE

        if not interaction_directory.exists():
            return ()

        interactions = []

        for path in sorted(interaction_directory.glob("*.json")):
            data = self.read_record(path, "interaction")

            if data is None:
                continue

            if user_id is not None and data.get("user_id") != user_id:
                continue

            interactions.append(self._interaction_from_data(data))

        interactions.sort(
            key=lambda interaction: (
                interaction.displayed_at,
                interaction.recommendation_id,
            )
        )

        return tuple(interactions)

    def list_pending_interactions(
        self,
        user_id: str | None = None,
    ) -> tuple[Interaction, ...]:
        """List interactions shown to a user that have no feedback yet."""

        return tuple(
            interaction
            for interaction in self.list_interactions(user_id=user_id)
            if self.load_feedback(interaction.recommendation_id) is None
        )

    def save_policy_state(
        self,
        policy_name: str,
        policy_version: str,
        state: Mapping[str, Any],
    ) -> None:
        """Persist a policy's serialized state."""

        if not isinstance(policy_name, str) or not policy_name.strip():
            raise ValueError("policy_name must be a non-empty string.")

        if not isinstance(policy_version, str) or not policy_version.strip():
            raise ValueError("policy_version must be a non-empty string.")

        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping.")

        identifier = _policy_identifier(policy_name, policy_version)
        path = self.record_path(POLICIES_RECORD_TYPE, identifier)

        data = {
            "policy_name": policy_name,
            "policy_version": policy_version,
            "state": state,
        }

        self.write_record(path, "policy_state", data)

    def load_policy_state(
        self,
        policy_name: str,
        policy_version: str,
    ) -> dict[str, Any] | None:
        """Load a policy's serialized state."""

        if not isinstance(policy_name, str) or not policy_name.strip():
            raise ValueError("policy_name must be a non-empty string.")

        if not isinstance(policy_version, str) or not policy_version.strip():
            raise ValueError("policy_version must be a non-empty string.")

        identifier = _policy_identifier(policy_name, policy_version)
        path = self.record_path(POLICIES_RECORD_TYPE, identifier)

        data = self.read_record(path, "policy_state")

        if data is None:
            return None

        if data.get("policy_name") != policy_name:
            raise ValueError("Stored policy name does not match.")

        if data.get("policy_version") != policy_version:
            raise ValueError("Stored policy version does not match.")

        state = data.get("state")

        if not isinstance(state, dict):
            raise ValueError("Stored policy state must be a JSON object.")

        return state
