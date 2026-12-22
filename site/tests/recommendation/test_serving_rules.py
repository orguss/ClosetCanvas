"""Serving rules: seeded determinism, random-arm uniformity, repeat control, stop rule, arms."""

import math
from collections import Counter

import numpy as np
import pytest

from closet_shared.catalog.product_catalog import ProductCatalog
from closet_site.recommendation import (
    InMemoryStorage,
    PolicyConfig,
    Recommender,
    SlateConfig,
    build_recommender_from_configs,
)
from closet_site.recommendation.domain.arms import LEARNED, RANDOM, assign_arm
from closet_site.recommendation.domain.seeding import derive_rng
from closet_site.recommendation.domain.settling import (
    NO_CHANGE_TO_SETTLE,
    ROUND_CAP,
    SessionProgress,
    is_no_change,
)
from closet_site.recommendation.domain.types import RankingFeedback


def _catalog(size: int, seed: int = 0) -> ProductCatalog:
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(size=(size, 8)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    product_ids = [f"p{index:03d}" for index in range(size)]
    metadata = [
        {"parent_asin": pid, "title": pid, "department": "Men"} for pid in product_ids
    ]
    return ProductCatalog(
        embeddings=embeddings,
        product_ids=product_ids,
        metadata_records=metadata,
    )


def _recommender(
    catalog: ProductCatalog,
    *,
    policy: str,
    seed: int,
    candidate_pool: int = 100,
    max_showings: int = 2,
    repeat_penalty: float = 0.5,
) -> Recommender:
    return build_recommender_from_configs(
        catalog,
        InMemoryStorage(),
        policy_config=PolicyConfig(name=policy),
        slate_config=SlateConfig(
            candidate_pool_size=candidate_pool,
            max_showings=max_showings,
            repeat_penalty=repeat_penalty,
        ),
        seed=seed,
    )


def _user(index: int) -> str:
    return f"{index:032x}"


def _chi_square_critical(degrees: int, z: float = 3.09) -> float:
    """Wilson-Hilferty approximation to the chi-square quantile (p = 0.001)."""
    term = 1 - 2 / (9 * degrees) + z * math.sqrt(2 / (9 * degrees))
    return degrees * term**3


class TestSeeding:
    def test_same_inputs_give_same_stream(self):
        first = derive_rng(3, "session", 4, "pool").integers(0, 10**9, size=5)
        second = derive_rng(3, "session", 4, "pool").integers(0, 10**9, size=5)

        assert np.array_equal(first, second)

    @pytest.mark.parametrize(
        "other",
        [(4, "session", 4, "pool"), (3, "other", 4, "pool"), (3, "session", 5, "pool")],
    )
    def test_any_input_change_gives_a_different_stream(self, other):
        base = derive_rng(3, "session", 4, "pool").integers(0, 10**12, size=4)
        changed = derive_rng(*other).integers(0, 10**12, size=4)

        assert not np.array_equal(base, changed)

    def test_purposes_are_independent(self):
        pool = derive_rng(3, "session", 4, "pool").integers(0, 10**12, size=4)
        slate = derive_rng(3, "session", 4, "slate").integers(0, 10**12, size=4)

        assert not np.array_equal(pool, slate)

    @pytest.mark.parametrize(
        "args",
        [
            (-1, "s", 0, "pool"),
            (True, "s", 0, "pool"),
            (0, "", 0, "pool"),
            (0, "s", -1, "pool"),
            (0, "s", 0, "unknown"),
        ],
    )
    def test_rejects_invalid_inputs(self, args):
        with pytest.raises(ValueError):
            derive_rng(*args)


class TestStopRule:
    def test_settles_after_two_consecutive_no_change_slates(self):
        progress = SessionProgress()
        for _ in range(NO_CHANGE_TO_SETTLE):
            progress = progress.record_ranking(no_change=True)

        assert progress.state == "settled"

    def test_a_change_resets_the_count(self):
        progress = SessionProgress().record_ranking(True).record_ranking(False)

        assert progress.consecutive_no_change == 0
        assert progress.state == "active"

    def test_settled_session_can_keep_ranking(self):
        progress = SessionProgress().record_ranking(True).record_ranking(True)
        progress = progress.record_ranking(no_change=False)

        assert progress.state == "active"

    def test_round_cap_stops_the_session(self):
        progress = SessionProgress()
        for _ in range(ROUND_CAP):
            progress = progress.record_ranking(no_change=False)

        assert progress.state == "stopped"
        assert progress.stop_reason == "round_cap"

    def test_user_stop_is_terminal(self):
        progress = SessionProgress().record_ranking(False).stop()

        assert progress.state == "stopped"
        with pytest.raises(ValueError, match="stopped"):
            progress.record_ranking(False)
        with pytest.raises(ValueError, match="already stopped"):
            progress.stop()

    def test_no_change_compares_order_not_membership(self):
        assert is_no_change(("a", "b"), ("a", "b"))
        assert not is_no_change(("a", "b"), ("b", "a"))


class TestArms:
    def test_learned_mode_always_learned(self):
        assert {assign_arm(_user(i), b"salt", "learned") for i in range(50)} == {
            LEARNED
        }

    def test_ab_assignment_is_stable_for_a_session(self):
        assert assign_arm("abc", b"salt", "ab") == assign_arm("abc", b"salt", "ab")

    def test_ab_split_is_balanced(self):
        arms = Counter(assign_arm(_user(i), b"salt", "ab") for i in range(10_000))

        expected = 5_000
        sigma = math.sqrt(10_000 * 0.25)
        assert abs(arms[LEARNED] - expected) < 5 * sigma
        assert set(arms) == {LEARNED, RANDOM}

    def test_new_salt_reshuffles_assignments(self):
        first = [assign_arm(_user(i), b"salt-1", "ab") for i in range(200)]
        second = [assign_arm(_user(i), b"salt-2", "ab") for i in range(200)]

        assert first != second

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match="arm mode"):
            assign_arm("abc", b"salt", "bogus")


class TestServingDeterminism:
    @staticmethod
    def _play(policy: str, rounds: int) -> list[tuple[str, ...]]:
        """Run rounds with a fresh recommender object, as a new process would."""
        catalog = _catalog(40)
        recommender = _recommender(catalog, policy=policy, seed=9)
        user = _user(1)
        orders = []
        for _ in range(rounds):
            slate = recommender.recommend(user)
            ranked = tuple(item.product_id for item in slate.items)
            orders.append(ranked)
            recommender.process_feedback(
                RankingFeedback(
                    recommendation_id=slate.recommendation_id,
                    user_id=user,
                    ranked_product_ids=tuple(reversed(ranked)),
                )
            )
        return orders

    @pytest.mark.parametrize("policy", ["btucb", "random"])
    def test_replay_in_a_new_process_gives_identical_slates(self, policy):
        first = self._play(policy, rounds=4)
        second = self._play(policy, rounds=4)

        assert first == second


class TestRandomArmUniformity:
    def test_first_slot_is_uniform_over_the_catalog(self):
        catalog = _catalog(12)
        counts: Counter[str] = Counter()

        for index in range(1200):
            recommender = _recommender(
                catalog,
                policy="random",
                candidate_pool=12,
                seed=5,
            )
            slate = recommender.recommend(_user(index))
            counts[slate.items[0].product_id] += 1

        expected = 1200 / 12
        statistic = sum(
            (counts[product_id] - expected) ** 2 / expected
            for product_id in catalog.product_ids
        )
        assert statistic < _chi_square_critical(degrees=11)


class TestRepeatControl:
    def test_hard_cap_never_offers_a_product_more_than_twice(self):
        catalog = _catalog(60)
        recommender = _recommender(
            catalog,
            policy="btucb",
            candidate_pool=60,
            seed=2,
            max_showings=2,
        )
        user = _user(7)

        for _ in range(12):
            slate = recommender.recommend(user)
            ranked = tuple(item.product_id for item in slate.items)
            recommender.process_feedback(
                RankingFeedback(
                    recommendation_id=slate.recommendation_id,
                    user_id=user,
                    ranked_product_ids=tuple(reversed(ranked)),
                )
            )

        shown = Counter(
            product_id
            for interaction in recommender.storage.list_interactions(user_id=user)
            for product_id in interaction.displayed_product_ids
        )
        assert max(shown.values()) <= 2

    def test_repeat_penalty_reduces_repeats(self):
        catalog = _catalog(60)

        def repeats(penalty: float, label: str) -> int:
            recommender = _recommender(
                catalog,
                policy="btucb",
                candidate_pool=60,
                seed=4,
                repeat_penalty=penalty,
                max_showings=10,
            )
            user = _user(3)
            for _ in range(8):
                slate = recommender.recommend(user)
                ranked = tuple(item.product_id for item in slate.items)
                recommender.process_feedback(
                    RankingFeedback(
                        recommendation_id=slate.recommendation_id,
                        user_id=user,
                        ranked_product_ids=ranked,
                    )
                )
            shown = Counter(
                product_id
                for interaction in recommender.storage.list_interactions(user_id=user)
                for product_id in interaction.displayed_product_ids
            )
            return sum(count - 1 for count in shown.values() if count > 1)

        assert repeats(penalty=5.0, label="penalised") <= repeats(
            penalty=0.0, label="plain"
        )
