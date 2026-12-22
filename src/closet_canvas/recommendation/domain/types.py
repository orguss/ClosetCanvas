"""Shared data structures for the Closet Canvas RL recommender."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from closet_canvas.kernel import (
    normalize_ids,
    validate_finite_number,
    validate_id,
    validate_nonnegative_integer,
    validate_timestamp,
)


@dataclass(frozen=True, slots=True)
class UserPreferenceState:
    """Store a user's current embedding-based preference representation."""

    user_id: str
    preference: tuple[float, ...] | None = None
    interaction_count: int = 0
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # Onboarding prior: the preference right after onboarding. None before onboarding.
    prior: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        validate_id(self.user_id, "user_id")
        validate_nonnegative_integer(self.interaction_count, "interaction_count")
        validate_timestamp(self.updated_at, "updated_at")
        object.__setattr__(
            self, "preference", _validated_vector(self.preference, "preference")
        )
        object.__setattr__(self, "prior", _validated_vector(self.prior, "prior"))


def _validated_vector(values: Any, field_name: str) -> tuple[float, ...] | None:
    if values is None:
        return None

    if isinstance(values, (str, bytes)):
        raise ValueError(f"{field_name} must be a numeric sequence.")

    try:
        vector = tuple(validate_finite_number(value, field_name) for value in values)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be a numeric sequence.") from exc

    if not vector:
        raise ValueError(f"{field_name} must not be empty.")

    return vector


@dataclass(frozen=True, slots=True)
class RankingFeedback:
    """Represent a user's ordered ranking of recommended products."""

    recommendation_id: str
    user_id: str
    ranked_product_ids: tuple[str, ...]
    submitted_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        validate_id(self.recommendation_id, "recommendation_id")
        validate_id(self.user_id, "user_id")
        validate_timestamp(self.submitted_at, "submitted_at")

        object.__setattr__(
            self,
            "ranked_product_ids",
            normalize_ids(self.ranked_product_ids, "ranked_product_ids"),
        )


@dataclass(frozen=True, slots=True)
class RecommendationItem:
    """Represent a product's position in a recommendation slate."""

    product_id: str
    position: int

    def __post_init__(self) -> None:
        validate_id(self.product_id, "product_id")
        validate_nonnegative_integer(self.position, "position")


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Record a policy's estimates and selection information for a product."""

    product_id: str
    position: int
    expected_reward: float | None = None
    uncertainty: float | None = None
    selection_probability: float | None = None

    def __post_init__(self) -> None:
        validate_id(self.product_id, "product_id")
        validate_nonnegative_integer(self.position, "position")

        if self.expected_reward is not None:
            object.__setattr__(
                self,
                "expected_reward",
                validate_finite_number(self.expected_reward, "expected_reward"),
            )

        if self.uncertainty is not None:
            object.__setattr__(
                self,
                "uncertainty",
                validate_finite_number(
                    self.uncertainty,
                    "uncertainty",
                    minimum=0.0,
                ),
            )

        if self.selection_probability is not None:
            object.__setattr__(
                self,
                "selection_probability",
                validate_finite_number(
                    self.selection_probability,
                    "selection_probability",
                    minimum=0.0,
                    maximum=1.0,
                ),
            )


@dataclass(frozen=True, slots=True)
class RecommendationSlate:
    """Represent a recommendation slate and its associated policy decisions."""

    recommendation_id: str
    user_id: str
    items: tuple[RecommendationItem, ...]
    policy_name: str
    policy_version: str
    decisions: tuple[PolicyDecision, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    decision_state: UserPreferenceState | None = None
    candidate_product_ids: tuple[str, ...] = ()
    propensity: float | None = None
    # Softmax temperature the slate was drawn at: 0 for argmax, None for a uniform draw.
    temperature: float | None = None

    def __post_init__(self) -> None:
        validate_id(self.recommendation_id, "recommendation_id")
        validate_id(self.user_id, "user_id")
        validate_id(self.policy_name, "policy_name")
        validate_id(self.policy_version, "policy_version")
        validate_timestamp(self.created_at, "created_at")

        if self.temperature is not None:
            object.__setattr__(
                self,
                "temperature",
                validate_finite_number(self.temperature, "temperature", minimum=0.0),
            )

        if self.propensity is not None:
            object.__setattr__(
                self,
                "propensity",
                validate_finite_number(
                    self.propensity,
                    "propensity",
                    minimum=0.0,
                    maximum=1.0,
                ),
            )

        if self.decision_state is not None:
            if not isinstance(self.decision_state, UserPreferenceState):
                raise ValueError("decision_state must be a UserPreferenceState.")

            if self.decision_state.user_id != self.user_id:
                raise ValueError("decision_state user_id must match the slate user_id.")

            if self.decision_state.preference is None:
                raise ValueError("decision_state must contain a preference vector.")

        candidate_product_ids = normalize_ids(
            self.candidate_product_ids,
            "candidate_product_ids",
        )

        try:
            items = tuple(self.items)
            decisions = tuple(self.decisions)
        except TypeError as exc:
            raise ValueError("items and decisions must be iterable.") from exc

        if not items:
            raise ValueError("A recommendation slate must contain at least one item.")

        if not all(isinstance(item, RecommendationItem) for item in items):
            raise ValueError("items must contain RecommendationItem instances.")

        if not all(isinstance(decision, PolicyDecision) for decision in decisions):
            raise ValueError("decisions must contain PolicyDecision instances.")

        product_ids = [item.product_id for item in items]
        if len(product_ids) != len(set(product_ids)):
            raise ValueError(
                "A recommendation slate cannot contain duplicate products."
            )

        positions = [item.position for item in items]
        if sorted(positions) != list(range(len(items))):
            raise ValueError("Slate positions must be contiguous and start at zero.")

        item_by_position = {item.position: item.product_id for item in items}
        decision_positions = [decision.position for decision in decisions]

        if len(decision_positions) != len(set(decision_positions)):
            raise ValueError("Policy decision positions must be unique.")

        for decision in decisions:
            if item_by_position.get(decision.position) != decision.product_id:
                raise ValueError(
                    "Each policy decision must match its displayed slate item."
                )

        if candidate_product_ids and not set(product_ids).issubset(
            candidate_product_ids
        ):
            raise ValueError(
                "Slate items must belong to candidate_product_ids when a pool is recorded."
            )

        object.__setattr__(self, "items", items)
        object.__setattr__(self, "decisions", decisions)
        object.__setattr__(self, "candidate_product_ids", candidate_product_ids)


@dataclass(frozen=True, slots=True)
class Interaction:
    """Record the products actually displayed to a user."""

    recommendation_id: str
    user_id: str
    displayed_product_ids: tuple[str, ...]
    policy_name: str
    policy_version: str
    displayed_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        validate_id(self.recommendation_id, "recommendation_id")
        validate_id(self.user_id, "user_id")
        validate_id(self.policy_name, "policy_name")
        validate_id(self.policy_version, "policy_version")
        validate_timestamp(self.displayed_at, "displayed_at")

        object.__setattr__(
            self,
            "displayed_product_ids",
            normalize_ids(self.displayed_product_ids, "displayed_product_ids"),
        )
