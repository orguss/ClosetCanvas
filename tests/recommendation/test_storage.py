"""What every RecommenderStorage does, in memory and in Postgres."""

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

from closet_canvas.recommendation.adapters.memory import InMemoryStorage
from closet_canvas.recommendation.adapters.postgres import PostgresSessions
from closet_canvas.recommendation.application.ports import RecommenderStorage
from closet_canvas.recommendation.domain.session import Session
from closet_canvas.recommendation.domain.types import (
    Interaction,
    PolicyDecision,
    RankingFeedback,
    RecommendationItem,
    RecommendationSlate,
    UserPreferenceState,
)

USER = "0" * 32
NOW = datetime(2026, 12, 22, 12, 0, 0, 123456, tzinfo=UTC)
TASTE = UserPreferenceState(
    user_id=USER,
    preference=(0.1, -1 / 3, 1e-17),
    interaction_count=4,
    updated_at=NOW,
    prior=(0.0, 2 / 3, 1.0),
)
SLATE = RecommendationSlate(
    recommendation_id="slate-1",
    user_id=USER,
    items=(RecommendationItem("a", 0), RecommendationItem("b", 1)),
    policy_name="btucb",
    policy_version="1",
    decisions=(
        PolicyDecision("a", 0, 0.7, 0.2, 0.5),
        PolicyDecision("b", 1, 1 / 3, 0.1, 0.25),
    ),
    created_at=NOW,
    decision_state=TASTE,
    candidate_product_ids=("a", "b", "c"),
    propensity=0.125,
    temperature=2.0,
)
SHOWN = Interaction(
    recommendation_id="slate-1",
    user_id=USER,
    displayed_product_ids=("b", "a"),
    policy_name="btucb",
    policy_version="1",
    displayed_at=NOW,
)
RANKING = RankingFeedback("slate-1", USER, ("a", "b"), submitted_at=NOW)


@pytest.fixture(params=["memory", "postgres"])
def storage(request) -> Iterator[RecommenderStorage]:
    if request.param == "memory":
        yield InMemoryStorage()
        return
    request.getfixturevalue("stock")(["a", "b", "c"])
    sessions = PostgresSessions(request.getfixturevalue("database"))
    sessions.create(
        Session(
            session_id=USER, arm="learned", display_order="model", policy_name="btucb"
        )
    )
    with sessions.open(USER) as opened:
        yield opened


def test_nothing_is_stored_at_first(storage: RecommenderStorage) -> None:
    assert storage.load_preference_state(USER) is None
    assert storage.load_policy_state("btucb", "1") is None
    assert storage.load_recommendation_slate("slate-1") is None
    assert storage.load_interaction("slate-1") is None
    assert storage.load_feedback("slate-1") is None
    assert storage.list_interactions(USER) == ()


def test_taste_round_trips_exactly(storage: RecommenderStorage) -> None:
    storage.save_preference_state(TASTE)

    assert storage.load_preference_state(USER) == TASTE


def test_policy_state_belongs_to_one_policy_version(
    storage: RecommenderStorage,
) -> None:
    storage.save_policy_state("btucb", "1", {"users": {USER: [1 / 3, 1e-17]}})

    assert storage.load_policy_state("btucb", "1") == {"users": {USER: [1 / 3, 1e-17]}}
    assert storage.load_policy_state("btucb", "2") is None


def test_slate_keeps_the_model_order_and_the_shown_order(
    storage: RecommenderStorage,
) -> None:
    storage.save_preference_state(TASTE)
    storage.save_slate(SLATE, SHOWN)

    assert storage.load_recommendation_slate("slate-1") == SLATE
    assert storage.load_interaction("slate-1") == SHOWN
    assert storage.load_feedback("slate-1") is None


def test_ranking_is_saved_with_what_was_learned(storage: RecommenderStorage) -> None:
    storage.save_slate(SLATE, SHOWN)

    storage.save_feedback_update(RANKING, TASTE, "btucb", "1", {"seen": 1})

    assert storage.load_feedback("slate-1") == RANKING
    assert storage.load_preference_state(USER) == TASTE
    assert storage.load_policy_state("btucb", "1") == {"seen": 1}


def test_slates_are_listed_oldest_first(storage: RecommenderStorage) -> None:
    later = datetime(2026, 12, 22, 12, 1, tzinfo=UTC)
    second_slate = RecommendationSlate(
        recommendation_id="slate-0",
        user_id=USER,
        items=(RecommendationItem("c", 0),),
        policy_name="btucb",
        policy_version="1",
        created_at=later,
    )
    second_shown = Interaction("slate-0", USER, ("c",), "btucb", "1", later)
    storage.save_slate(SLATE, SHOWN)
    storage.save_feedback_update(RANKING, TASTE, "btucb", "1", {})

    storage.save_slate(second_slate, second_shown)

    assert storage.list_interactions(USER) == (SHOWN, second_shown)
