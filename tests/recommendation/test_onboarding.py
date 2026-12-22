"""Onboarding template selection, pairwise feedback, and the preference seed."""

from itertools import combinations

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.recommendation.adapters.memory import InMemoryStorage
from closet_canvas.recommendation.domain.onboarding import (
    PICK_COUNT,
    TEMPLATE_SIZE,
    onboarding_feedback,
    select_template,
)


def _random_embeddings(count: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return {f"p{index:04d}": vector for index, vector in enumerate(vectors)}


def _mean_pairwise_cosine(
    embeddings: dict[str, np.ndarray], ids: tuple[str, ...]
) -> float:
    values = [float(embeddings[a] @ embeddings[b]) for a, b in combinations(ids, 2)]
    return float(np.mean(values))


def test_template_has_distinct_products_and_is_deterministic() -> None:
    embeddings = _random_embeddings(300)

    first = select_template(embeddings)
    again = select_template(dict(reversed(list(embeddings.items()))))

    assert len(first) == TEMPLATE_SIZE
    assert len(set(first)) == TEMPLATE_SIZE
    assert first == again


def test_template_spreads_further_than_an_arbitrary_slice() -> None:
    embeddings = _random_embeddings(300)
    template = select_template(embeddings)
    arbitrary = tuple(sorted(embeddings)[:TEMPLATE_SIZE])

    assert _mean_pairwise_cosine(embeddings, template) < _mean_pairwise_cosine(
        embeddings, arbitrary
    )


def test_template_comes_from_the_typical_half() -> None:
    embeddings = _random_embeddings(300)
    matrix = np.stack(list(embeddings.values()))
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    centrality = unit @ unit.mean(axis=0)
    cutoff = np.sort(centrality)[len(centrality) // 2]
    typical_ids = {
        pid
        for pid, value in zip(embeddings, centrality, strict=True)
        if value >= cutoff
    }

    template = select_template(embeddings)

    assert set(template) <= typical_ids


def test_template_needs_enough_products() -> None:
    with pytest.raises(ValueError, match="at least"):
        select_template(_random_embeddings(TEMPLATE_SIZE - 1))


def test_feedback_makes_every_pick_beat_every_unpicked_product() -> None:
    template = tuple(f"t{index}" for index in range(TEMPLATE_SIZE))
    picked = template[:PICK_COUNT]

    processed = onboarding_feedback("user-1", template, picked)

    unpicked = template[PICK_COUNT:]
    assert len(processed.pairwise_preferences) == PICK_COUNT * len(unpicked)
    assert set(processed.pairwise_preferences) == {
        (winner, loser) for winner in picked for loser in unpicked
    }
    rewards = dict(processed.rewards)
    assert all(rewards[product_id] == 1.0 for product_id in picked)
    assert all(rewards[product_id] == 0.0 for product_id in unpicked)


@pytest.mark.parametrize(
    ("picked", "message"),
    [
        (("t0", "t1"), "exactly"),
        (("t0", "t0", "t1"), "unique"),
        (("t0", "t1", "outside"), "from the template"),
    ],
)
def test_invalid_picks_are_rejected(picked, message) -> None:
    template = tuple(f"t{index}" for index in range(TEMPLATE_SIZE))

    with pytest.raises(ValueError, match=message):
        onboarding_feedback("user-1", template, picked)


def test_onboarding_seeds_preference_toward_picks() -> None:
    from closet_canvas.recommendation.application.factory import (
        build_recommender_from_configs,
    )
    from closet_canvas.recommendation.domain.config import (
        PolicyConfig,
        PreferenceConfig,
        SlateConfig,
    )

    embeddings = _random_embeddings(60, seed=3)
    catalog = ProductCatalog(
        embeddings=np.stack(list(embeddings.values())),
        product_ids=list(embeddings),
        metadata_records=[{"parent_asin": pid, "title": pid} for pid in embeddings],
    )
    recommender = build_recommender_from_configs(
        catalog,
        InMemoryStorage(),
        policy_config=PolicyConfig(name="btucb"),
        slate_config=SlateConfig(size=5, candidate_pool_size=len(embeddings)),
        seed=0,
        preference_config=PreferenceConfig(variant="gradient"),
    )
    recommender.get_user_state(user_id="u1", embedding_dimension=16)
    template = select_template(embeddings)
    picked = template[:PICK_COUNT]
    unpicked = template[PICK_COUNT:]

    state = recommender.onboard("u1", template, picked)

    preference = np.asarray(state.preference)
    picked_scores = [float(preference @ embeddings[pid]) for pid in picked]
    unpicked_scores = [float(preference @ embeddings[pid]) for pid in unpicked]
    assert min(picked_scores) > max(unpicked_scores)
    assert state.interaction_count == 1

    with pytest.raises(ValueError, match="only allowed before"):
        recommender.onboard("u1", template, picked)
