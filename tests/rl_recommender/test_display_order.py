"""Display order: model rank order versus a seeded shuffle of the same products."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from closet_canvas.recommendation.application.recommender import Recommender
from closet_canvas.recommendation.domain.arms import (
    MODEL_ORDER,
    RANDOM_ORDER,
    assign_display_order,
)

IDS = tuple(f"product-{index}" for index in range(5))


def _display(order: str, user_id: str = "user-1", count: int = 0, seed: int = 7):
    fake = SimpleNamespace(seed=seed)
    return Recommender._display_order(fake, IDS, order, user_id, count)


def test_model_order_is_identity() -> None:
    assert _display("model") == IDS


def test_random_order_is_a_permutation_of_the_same_products() -> None:
    shown = _display("random")
    assert sorted(shown) == sorted(IDS)


def test_random_order_is_reproducible_for_same_seed_and_round() -> None:
    assert _display("random", count=3) == _display("random", count=3)


def test_random_order_changes_across_rounds() -> None:
    orders = {_display("random", count=count) for count in range(10)}
    assert len(orders) > 1


def test_unknown_display_order_is_rejected() -> None:
    with pytest.raises(ValueError, match="display_order"):
        _display("reverse")


def test_fixed_modes_ignore_session_id() -> None:
    assert assign_display_order("s1", b"k", "model") == MODEL_ORDER
    assert assign_display_order("s1", b"k", "random") == RANDOM_ORDER


def test_ab_split_is_deterministic_per_session() -> None:
    first = assign_display_order("session-a", b"salt", "ab")
    assert first == assign_display_order("session-a", b"salt", "ab")
    assert first in {MODEL_ORDER, RANDOM_ORDER}


def test_ab_split_is_roughly_balanced() -> None:
    sessions = [f"session-{index}" for index in range(2000)]
    random_share = sum(
        assign_display_order(session, b"salt", "ab") == RANDOM_ORDER
        for session in sessions
    ) / len(sessions)
    assert 0.45 < random_share < 0.55


def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="display order mode"):
        assign_display_order("s1", b"k", "reverse")


def test_ab_requires_session_id() -> None:
    with pytest.raises(ValueError, match="session_id"):
        assign_display_order("", b"k", "ab")
