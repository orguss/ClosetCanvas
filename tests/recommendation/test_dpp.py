"""Tests for the greedy MAP DPP slate option (plan C23)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import SlateConfig
from closet_canvas.recommendation.domain.slate import SlateBuilder
from tests.recommendation.test_slate import (  # noqa: F401 (fixtures)
    candidate_embeddings,
    context,
    user_state,
)

EMBEDDINGS = {
    "a": np.array([1.0, 0.0, 0.0]),
    "b": np.array([0.99, 0.1, 0.0]),  # near-duplicate of a
    "c": np.array([0.0, 1.0, 0.0]),
    "d": np.array([0.0, 0.0, 1.0]),
    "e": np.array([0.7, 0.7, 0.0]),
    "f": np.array([0.0, 0.7, 0.7]),
}
RELEVANCE = {"a": 1.0, "b": 0.9, "c": 0.8, "d": 0.6, "e": 0.5, "f": 0.4}


def _kernel() -> tuple[list[str], np.ndarray]:
    ids = sorted(EMBEDDINGS)
    matrix = np.array([EMBEDDINGS[i] / np.linalg.norm(EMBEDDINGS[i]) for i in ids])
    quality = np.exp(np.array([RELEVANCE[i] for i in ids]))
    return ids, quality[:, None] * (matrix @ matrix.T) * quality[None, :]


def _det(kernel: np.ndarray, indices: tuple[int, ...]) -> float:
    return float(np.linalg.det(kernel[np.ix_(indices, indices)]))


def test_greedy_matches_brute_force_on_six_items() -> None:
    ids, kernel = _kernel()
    greedy = SlateBuilder.dpp_order(RELEVANCE, EMBEDDINGS, size=3)
    greedy_indices = tuple(sorted(ids.index(i) for i in greedy))

    best = max(
        (_det(kernel, subset) for subset in combinations(range(len(ids)), 3)),
    )

    # Greedy MAP is an approximation in general; this 6-item case is checked exactly.
    assert _det(kernel, greedy_indices) == pytest.approx(best, rel=1e-9)


def test_dpp_does_not_pick_near_duplicates_together() -> None:
    picks = SlateBuilder.dpp_order(RELEVANCE, EMBEDDINGS, size=2)

    assert not {"a", "b"} <= set(picks)


def test_dpp_returns_distinct_ids() -> None:
    picks = SlateBuilder.dpp_order(RELEVANCE, EMBEDDINGS, size=5)

    assert len(picks) == len(set(picks)) == 5


def test_dpp_needs_zero_temperature() -> None:
    with pytest.raises(ValueError, match="temperature 0"):
        SlateConfig(slate_method="dpp", temperature=0.5)


def test_default_method_is_mmr() -> None:
    assert SlateConfig().slate_method == "mmr"


def test_unknown_method_rejected() -> None:
    with pytest.raises(ValueError, match="slate_method"):
        SlateConfig(slate_method="bogus")


def test_build_with_dpp_logs_deterministic_slots(context) -> None:  # noqa: F811
    from closet_canvas.recommendation.domain.policies import GreedyPolicy

    builder = SlateBuilder(
        config=SlateConfig(
            size=3,
            candidate_pool_size=len(context.candidate_embeddings),
            slate_method="dpp",
            temperature=0.0,
            diversity_weight=0.0,
        ),
        seed=0,
    )

    slate = builder.build(GreedyPolicy(), context)

    assert len(slate.items) == 3
    assert all(decision.selection_probability == 1.0 for decision in slate.decisions)
