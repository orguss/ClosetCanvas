"""Integration tests for the synthetic-user harness."""

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.evaluation import (
    PROFILES,
    PersonaProfile,
    SyntheticUser,
    build_recommender,
    run_rounds,
)
from closet_canvas.recommendation.adapters.storage import (
    RecommenderStorage,
    StorageConfig,
)
from closet_canvas.recommendation.application.recommender import Recommender
from closet_canvas.recommendation.domain.config import SlateConfig
from closet_canvas.recommendation.domain.feedback import FeedbackProcessor
from closet_canvas.recommendation.domain.policies import (
    GreedyPolicy,
    LinUCBPolicy,
    RandomPolicy,
)
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.slate import SlateBuilder
from closet_canvas.recommendation.domain.types import UserPreferenceState

EMBEDDINGS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.1, 0.9, 0.0, 0.0],
        [0.0, 0.8, 0.2, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.1, 0.9, 0.0],
        [0.0, 0.0, 0.8, 0.2],
        [0.0, 0.0, 0.0, 1.0],
        [0.1, 0.0, 0.0, 0.9],
        [0.0, 0.1, 0.0, 0.8],
    ],
    dtype=np.float32,
)


@pytest.fixture
def catalog() -> ProductCatalog:
    product_ids = [f"p{index:02d}" for index in range(len(EMBEDDINGS))]
    metadata = [
        {
            "parent_asin": product_id,
            "title": f"Product {index}",
            "department": "Men" if index % 2 == 0 else "Women",
        }
        for index, product_id in enumerate(product_ids)
    ]
    return ProductCatalog(
        embeddings=EMBEDDINGS,
        product_ids=product_ids,
        metadata_records=metadata,
    )


def test_stable_user_improves_preference_recovery(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="stable-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=7,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "stable",
        policy="linucb",
        candidate_pool=len(catalog),
        seed=7,
        max_showings=10,
    )

    results = run_rounds(recommender, user, rounds=6)

    assert results[-1].recovery_cosine > results[0].recovery_cosine
    assert results[-1].interaction_count == 6


def test_noisy_user_ranks_differently_from_stable(catalog: ProductCatalog) -> None:
    anchors = catalog.embeddings[[0]]
    exact_profile = PersonaProfile(name="exact", temperature=1e-6, swap_probability=0.0)
    exact = SyntheticUser("exact", anchors, exact_profile, seed=3)
    noisy = SyntheticUser("noisy", anchors, PROFILES["noisy"], seed=3)

    exact_order = exact.rank(catalog.product_ids, catalog)
    noisy_order = noisy.rank(catalog.product_ids, catalog)

    assert exact_order[:3] == ("p00", "p01", "p02")
    assert exact_order != noisy_order


def test_rank_uses_explicit_embeddings_instead_of_catalog() -> None:
    exact_profile = PersonaProfile(name="exact", temperature=1e-6)
    user = SyntheticUser("u", np.array([[1.0, 0.0]]), exact_profile, seed=0)
    explicit = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    ranked = user.rank(("p00", "p01"), embeddings=explicit)

    assert ranked == ("p00", "p01")


def test_rank_requires_catalog_or_embeddings() -> None:
    user = SyntheticUser("u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0)

    with pytest.raises(ValueError, match="catalog or embeddings"):
        user.rank(("p00", "p01"))


def test_utilities_returns_zero_when_embedding_matches_offset() -> None:
    offset = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    user = SyntheticUser(
        "u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0, offset=offset
    )

    assert user.utilities(EMBEDDINGS[[0]])[0] == pytest.approx(0.0)


def test_disjoint_adjacent_swaps_do_not_cascade(catalog: ProductCatalog) -> None:
    swap_only = PersonaProfile(name="swap-only", temperature=1e-6, swap_probability=1.0)
    user = SyntheticUser("swap-only", EMBEDDINGS[[0]], swap_only, seed=3)

    ranked = user.rank(("p00", "p01", "p02", "p03"), catalog)

    assert ranked == ("p01", "p00", "p03", "p02")


def test_episodes_keep_the_user_state(catalog: ProductCatalog, tmp_path) -> None:
    user = SyntheticUser(
        user_id="episode-1",
        anchors=catalog.embeddings[[3]],
        profile=PROFILES["stable"],
        seed=11,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "episodes",
        candidate_pool=len(catalog),
        seed=11,
        max_showings=10,
    )

    first = run_rounds(recommender, user, rounds=3)
    second = run_rounds(recommender, user, rounds=3)

    assert first[-1].interaction_count == 3
    assert second[-1].interaction_count == 6
    assert second[-1].recovery_cosine > 0.5


def test_run_rounds_cold_starts_without_starter_seed(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="cold-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=4,
    )
    recommender = build_recommender(
        catalog, tmp_path / "cold", candidate_pool=len(catalog), seed=4
    )

    results = run_rounds(recommender, user, rounds=2)

    assert len(results) == 2
    assert results[-1].interaction_count == 2


def test_evolving_user_moves_its_preference() -> None:
    anchors = EMBEDDINGS[[0]]
    fixed = SyntheticUser("fixed", anchors, PROFILES["stable"], seed=5)
    evolving = SyntheticUser("evolving", anchors, PROFILES["evolving"], seed=5)

    fixed_before = fixed.preference.copy()
    fixed.step()
    assert np.allclose(fixed_before, fixed.preference)

    before = evolving.preference.copy()
    evolving.step()
    cosine = float(np.dot(before, evolving.preference))
    assert 0.0 < cosine < 1.0


def test_multi_anchor_step_drifts_all_anchors(catalog: ProductCatalog) -> None:
    drifting = PersonaProfile(name="div-drift", anchors=3, drift_rate=0.1)
    user = SyntheticUser("div-drift", catalog.embeddings[[0, 3, 6]], drifting, seed=5)
    before = user.anchors.copy()

    user.step()

    assert not np.allclose(before[0], user.anchors[0])
    assert not np.allclose(before[1], user.anchors[1])
    assert not np.allclose(before[2], user.anchors[2])


def test_synthetic_user_preference_returns_copy() -> None:
    user = SyntheticUser("u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0)
    pref = user.preference
    pref[:] = 0.0

    assert np.allclose(user.preference, np.array([1.0, 0.0, 0.0, 0.0]))


def test_synthetic_user_copies_offset_array() -> None:
    offset = np.array([0.1, 0.2, 0.0, 0.0], dtype=np.float64)
    user = SyntheticUser(
        "u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0, offset=offset
    )
    before = user.utilities(EMBEDDINGS[[0, 3]]).copy()

    offset[:] = 0.0

    assert np.allclose(user.utilities(EMBEDDINGS[[0, 3]]), before)


def test_recovery_cosine_measures_direct_alignment_for_offset_user() -> None:
    offset = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64)
    centered_anchor = np.array([[1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0, 0.0]])
    user = SyntheticUser(
        "u", centered_anchor, PROFILES["stable"], seed=0, offset=offset
    )

    assert user.recovery_cosine(
        np.array([1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0, 0.0])
    ) == pytest.approx(1.0)


def test_utilities_and_rank_handle_empty_inputs(catalog: ProductCatalog) -> None:
    user = SyntheticUser("u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0)

    assert user.utilities(np.empty((0, 4))).shape == (0,)
    assert user.rank((), catalog) == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "   "}, "name"),
        ({"name": "bad-zero", "anchors": 0}, "anchors"),
        ({"name": "bad-bool", "anchors": True}, "anchors"),
        ({"name": "bad-float", "anchors": 1.5}, "anchors"),
        ({"name": "bad-temp", "temperature": 0.0}, "temperature"),
        ({"name": "bad-nan", "temperature": float("nan")}, "temperature"),
        ({"name": "bad-inf", "temperature": float("inf")}, "temperature"),
        ({"name": "bad-drift", "drift_rate": -0.1}, "drift_rate"),
        ({"name": "bad-swap", "swap_probability": 1.1}, "swap_probability"),
    ],
)
def test_persona_profile_rejects_invalid_parameters(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        PersonaProfile(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("user_id", "anchors", "seed", "department", "offset", "match"),
    [
        ("  ", EMBEDDINGS[[0]], 0, None, None, "user_id"),
        ("u", EMBEDDINGS[[0]], -1, None, None, "seed"),
        ("u", EMBEDDINGS[[0]], True, None, None, "seed"),
        ("u", np.zeros((1, 4)), 0, None, None, "anchors"),
        ("u", np.array([[1.0, np.nan, 0.0, 0.0]]), 0, None, None, "anchors"),
        ("u", np.empty((1, 0)), 0, None, None, "anchors"),
        ("u", np.array([[True, False, False, False]]), 0, None, None, "anchors"),
        ("u", np.array([[1.0 + 1.0j, 0.0, 0.0, 0.0]]), 0, None, None, "anchors"),
        ("u", EMBEDDINGS[[0]], 0, "  ", None, "department"),
        ("u", EMBEDDINGS[[0]], 0, None, np.array([0.0, 0.0]), "offset"),
        ("u", EMBEDDINGS[[0]], 0, None, np.array([0.0, np.nan, 0.0, 0.0]), "offset"),
        (
            "u",
            EMBEDDINGS[[0]],
            0,
            None,
            np.array([True, False, False, False]),
            "offset",
        ),
        (
            "u",
            EMBEDDINGS[[0]],
            0,
            None,
            np.array([1.0 + 1.0j, 0.0, 0.0, 0.0]),
            "offset",
        ),
    ],
)
def test_synthetic_user_rejects_invalid_init_inputs(
    user_id: str,
    anchors: np.ndarray,
    seed: int,
    department: str | None,
    offset: np.ndarray | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        SyntheticUser(
            user_id,
            anchors,
            PROFILES["stable"],
            seed=seed,
            department=department,
            offset=offset,
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.ones((2, 3)),
        np.array([[1.0, np.nan, 0.0, 0.0]]),
        np.zeros((1, 4)),
        np.array([[True, False, False, False]]),
        np.array([[1.0 + 1.0j, 0.0, 0.0, 0.0]]),
    ],
)
def test_synthetic_user_rejects_invalid_utilities_inputs(
    embeddings: np.ndarray,
) -> None:
    user = SyntheticUser("u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0)

    with pytest.raises(ValueError, match="embeddings"):
        user.utilities(embeddings)


@pytest.mark.parametrize(
    "estimate",
    [
        np.array([1.0, 0.0]),
        np.array([1.0, np.nan, 0.0, 0.0]),
        np.array([True, False, False, False]),
        np.array([1.0 + 1.0j, 0.0, 0.0, 0.0]),
    ],
)
def test_synthetic_user_rejects_invalid_recovery_cosine_inputs(
    estimate: np.ndarray,
) -> None:
    user = SyntheticUser("u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0)

    with pytest.raises(ValueError, match="estimate"):
        user.recovery_cosine(estimate)


@pytest.mark.parametrize(
    ("product_ids", "embeddings", "exc_type", "match"),
    [
        (("p00", "p01"), EMBEDDINGS[[0]], ValueError, "embeddings"),
        (("p00", "p01"), np.ones((2, 3)), ValueError, "embeddings"),
        ("p00", np.ones((3, 4)), TypeError, "product_ids"),
        ({"p00", "p01"}, np.ones((2, 4)), TypeError, "product_ids"),
        (("p00", "p00"), np.ones((2, 4)), ValueError, "unique"),
        ((" ", "p01"), np.ones((2, 4)), ValueError, "product_ids"),
    ],
)
def test_synthetic_user_rejects_invalid_rank_inputs(
    product_ids: object,
    embeddings: np.ndarray,
    exc_type: type[Exception],
    match: str,
) -> None:
    user = SyntheticUser("u", EMBEDDINGS[[0]], PROFILES["stable"], seed=0)
    small_catalog = ProductCatalog(
        embeddings=EMBEDDINGS[:2],
        product_ids=["p00", "p01"],
        metadata_records=[
            {"parent_asin": "p00", "title": "p00"},
            {"parent_asin": "p01", "title": "p01"},
        ],
    )

    with pytest.raises(exc_type, match=match):
        user.rank(product_ids, small_catalog, embeddings=embeddings)  # type: ignore[arg-type]


def test_multi_anchor_user_preference_and_recovery_cosine(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="diverse-1",
        anchors=catalog.embeddings[[0, 3, 6]],
        profile=PROFILES["diverse"],
        seed=2,
    )

    with pytest.raises(ValueError, match="multi-anchor"):
        _ = user.preference

    assert user.recovery_cosine(catalog.embeddings[3]) == pytest.approx(1.0)
    assert user.recovery_cosine(None) == 0.0

    recommender = build_recommender(
        catalog,
        tmp_path / "diverse",
        candidate_pool=len(catalog),
        seed=2,
    )
    results = run_rounds(recommender, user, rounds=2)
    assert len(results) == 2
    assert results[-1].recovery_cosine > 0.2


def test_build_recommender_supports_linucb_greedy_and_random(
    catalog: ProductCatalog, tmp_path
) -> None:
    linucb = build_recommender(catalog, tmp_path / "linucb")
    assert isinstance(linucb.policy, LinUCBPolicy)
    assert linucb.policy.config.exploration_coefficient == pytest.approx(1.0)

    greedy = build_recommender(catalog, tmp_path / "greedy", policy="greedy")
    assert isinstance(greedy.policy, GreedyPolicy)

    random_rec = build_recommender(catalog, tmp_path / "random", policy="random")
    assert isinstance(random_rec.policy, RandomPolicy)


def test_build_recommender_rejects_blank_storage_dir(catalog: ProductCatalog) -> None:
    with pytest.raises(ValueError, match="storage_dir"):
        build_recommender(catalog, "   ")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"policy": "eps-greedy"}, "name"),
        ({"seed": True}, "seed"),
        ({"policy": "greedy", "exploration": -1.0}, "exploration"),
        ({"policy": "random", "exploration": float("nan")}, "exploration"),
        ({"slate_size": 1}, "slate_size"),
    ],
)
def test_build_recommender_rejects_invalid_inputs(
    catalog: ProductCatalog,
    tmp_path,
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_recommender(catalog, tmp_path / "store", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("rounds", [0, True])
def test_run_rounds_rejects_invalid_rounds(
    catalog: ProductCatalog, tmp_path, rounds: int
) -> None:
    user = SyntheticUser("u", catalog.embeddings[[0]], PROFILES["stable"], seed=11)
    recommender = build_recommender(
        catalog, tmp_path / "bad-rounds", candidate_pool=len(catalog), seed=11
    )

    with pytest.raises(ValueError, match="rounds"):
        run_rounds(recommender, user, rounds=rounds)


def test_run_rounds_resumes_existing_state(catalog: ProductCatalog, tmp_path) -> None:
    user = SyntheticUser(
        user_id="episode-2",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=11,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "resume",
        candidate_pool=len(catalog),
        seed=11,
    )

    run_rounds(recommender, user, rounds=2)
    resumed = run_rounds(recommender, user, rounds=2)

    assert resumed[-1].interaction_count == 4


def test_run_rounds_records_exact_metrics_for_best_order(tmp_path) -> None:
    orthogonal = ProductCatalog(
        embeddings=np.eye(3, dtype=np.float32),
        product_ids=["a", "b", "c"],
        metadata_records=[
            {"parent_asin": "a", "title": "a"},
            {"parent_asin": "b", "title": "b"},
            {"parent_asin": "c", "title": "c"},
        ],
    )
    anchor = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    user = SyntheticUser("u-best", anchor, PROFILES["stable"], seed=0)
    recommender = build_recommender(
        orthogonal, tmp_path / "best", policy="greedy", slate_size=3, candidate_pool=3
    )
    recommender.storage.save_preference_state(
        UserPreferenceState(user_id="u-best", preference=(1.0, 0.0, 0.0))
    )

    results = run_rounds(recommender, user, rounds=1)

    assert results[0].ndcg == pytest.approx(1.0)
    assert results[0].tau == pytest.approx(0.81649658, abs=1e-6)


def test_run_rounds_records_exact_metrics_for_reversed_order(tmp_path) -> None:
    orthogonal = ProductCatalog(
        embeddings=np.eye(3, dtype=np.float32),
        product_ids=["a", "b", "c"],
        metadata_records=[
            {"parent_asin": "a", "title": "a"},
            {"parent_asin": "b", "title": "b"},
            {"parent_asin": "c", "title": "c"},
        ],
    )
    anchor = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    user = SyntheticUser("u-worst", anchor, PROFILES["stable"], seed=0)
    recommender = build_recommender(
        orthogonal, tmp_path / "worst", policy="greedy", slate_size=3, candidate_pool=3
    )
    recommender.storage.save_preference_state(
        UserPreferenceState(user_id="u-worst", preference=(-1.0, 0.0, 0.0))
    )

    results = run_rounds(recommender, user, rounds=1)

    assert results[0].ndcg == pytest.approx(0.84030303, abs=1e-6)
    assert results[0].tau == pytest.approx(-0.81649658, abs=1e-6)


def test_random_policy_executes_rounds_deterministically(
    catalog: ProductCatalog, tmp_path
) -> None:
    first_user = SyntheticUser(
        "rand-u", catalog.embeddings[[0]], PROFILES["stable"], seed=5
    )
    second_user = SyntheticUser(
        "rand-u", catalog.embeddings[[0]], PROFILES["stable"], seed=5
    )
    first_rec = build_recommender(
        catalog,
        tmp_path / "rand1",
        policy="random",
        candidate_pool=len(catalog),
        seed=5,
    )
    second_rec = build_recommender(
        catalog,
        tmp_path / "rand2",
        policy="random",
        candidate_pool=len(catalog),
        seed=5,
    )

    first = run_rounds(first_rec, first_user, rounds=3)
    second = run_rounds(second_rec, second_user, rounds=3)

    assert first == second
    assert first[-1].interaction_count == 3


def test_run_rounds_does_not_persist_starter_state_on_dimension_mismatch(
    catalog: ProductCatalog, tmp_path
) -> None:
    bad_user = SyntheticUser(
        "bad-dim", np.array([[1.0, 0.0]]), PROFILES["stable"], seed=0
    )
    recommender = build_recommender(
        catalog, tmp_path / "bad-dim", candidate_pool=len(catalog), seed=0
    )

    with pytest.raises(ValueError, match="dimension"):
        run_rounds(recommender, bad_user, rounds=1)

    assert recommender.storage.load_preference_state("bad-dim") is None


def test_run_rounds_rejects_single_item_catalog_without_writing_state(tmp_path) -> None:
    single = ProductCatalog(
        embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        product_ids=["only"],
        metadata_records=[{"parent_asin": "only", "title": "only"}],
    )
    user = SyntheticUser("single-u", np.array([[1.0, 0.0]]), PROFILES["stable"], seed=0)
    recommender = build_recommender(
        single, tmp_path / "single", slate_size=2, candidate_pool=2, seed=0
    )

    with pytest.raises(ValueError, match="eligible items"):
        run_rounds(recommender, user, rounds=1)

    assert recommender.storage.load_preference_state("single-u") is None


def test_run_rounds_rejects_incompatible_custom_recommender_without_writing_state(
    catalog: ProductCatalog, tmp_path
) -> None:
    custom = Recommender(
        catalog=catalog,
        preference_estimator=PreferenceEstimator(),
        feedback_processor=FeedbackProcessor(),
        policy=GreedyPolicy(),
        slate_builder=SlateBuilder(
            SlateConfig(size=1, candidate_pool_size=len(catalog)), seed=0
        ),
        storage=RecommenderStorage(StorageConfig(directory=tmp_path / "custom")),
    )
    user = SyntheticUser(
        "custom-u", catalog.embeddings[[0]], PROFILES["stable"], seed=0
    )

    with pytest.raises(ValueError, match="minimum_ranked_items"):
        run_rounds(custom, user, rounds=1)

    assert custom.storage.load_preference_state("custom-u") is None


def test_run_rounds_reports_regret_and_pairwise_accuracy(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="metrics-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=3,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "metrics",
        candidate_pool=len(catalog),
        seed=3,
    )

    results = run_rounds(recommender, user, rounds=3)

    for result in results:
        assert result.regret >= 0.0
        assert 0.0 <= result.pairwise_accuracy <= 1.0
        assert len(result.shown_product_ids) == 5
        assert len(set(result.shown_product_ids)) == 5


def test_same_seed_gives_identical_cold_start_slates(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="repro-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=7,
    )
    first = build_recommender(catalog, tmp_path / "a", candidate_pool=8, seed=7)
    second = build_recommender(catalog, tmp_path / "b", candidate_pool=8, seed=7)

    first_slate = first.recommend(user.user_id, department=None)
    second_slate = second.recommend(user.user_id, department=None)

    assert first_slate.candidate_product_ids == second_slate.candidate_product_ids
    assert [item.product_id for item in first_slate.items] == [
        item.product_id for item in second_slate.items
    ]


def test_first_round_metrics_describe_the_model_before_its_update(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="prior-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=3,
    )
    recommender = build_recommender(
        catalog, tmp_path / "prior", candidate_pool=len(catalog), seed=3
    )

    (first,) = run_rounds(recommender, user, rounds=1)

    # Zero preference before any feedback: every learned score ties, so pairwise
    # accuracy gets half credit and recovery is zero.
    assert first.pairwise_accuracy == pytest.approx(0.5)
    assert first.recovery_cosine == pytest.approx(0.0)
    assert first.interaction_count == 1
    assert first.round == 1


def test_btucb_runs_rounds_through_the_recommender(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="btucb-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=5,
    )
    recommender = build_recommender(
        catalog, tmp_path / "btucb", policy="btucb", candidate_pool=len(catalog), seed=5
    )

    results = run_rounds(recommender, user, rounds=3)

    assert [result.interaction_count for result in results] == [1, 2, 3]
    assert all(len(result.shown_product_ids) == 5 for result in results)


@pytest.mark.parametrize("policy", ["random", "greedy"])
def test_regret_uses_the_whole_catalog_reference(
    catalog: ProductCatalog, tmp_path, policy: str
) -> None:
    """Regret = best catalog item - best shown item, whatever the candidate pool."""
    user = SyntheticUser(
        user_id="reference-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=3,
    )
    utilities = user.utilities(
        catalog.embeddings,
        user.bias_for(catalog, catalog.product_ids),
    )
    recommender = build_recommender(
        catalog,
        tmp_path / policy,
        policy=policy,
        candidate_pool=6,
        seed=3,
    )

    result = run_rounds(recommender, user, rounds=1)[0]

    shown = [catalog.get_embedding_index(pid) for pid in result.shown_product_ids]
    expected = float(utilities.max() - utilities[shown].max())
    assert result.regret == pytest.approx(expected, abs=1e-9)
    assert result.regret >= 0.0


def test_round_metrics_populate_drift_and_retention(
    catalog: ProductCatalog, tmp_path
) -> None:
    anchor = catalog.embeddings[0]
    user = SyntheticUser(
        user_id="metrics-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=5,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "metrics",
        policy="linucb",
        candidate_pool=len(catalog),
        seed=5,
        max_showings=10,
    )

    results = run_rounds(recommender, user, rounds=3, retention_anchor=anchor)

    assert results[0].drift is None
    assert all(-1.0 <= r.drift <= 1.0 for r in results[1:])
    assert all(0.0 <= r.anchor_retention <= 1.0 for r in results)
    assert all(r.ranked_product_ids for r in results)
    assert all(isinstance(r.unchanged, bool) for r in results)


def test_retention_is_none_without_anchor(catalog: ProductCatalog, tmp_path) -> None:
    user = SyntheticUser(
        user_id="metrics-2",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=6,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "no-anchor",
        policy="linucb",
        candidate_pool=len(catalog),
        seed=6,
        max_showings=10,
    )

    results = run_rounds(recommender, user, rounds=2)

    assert all(r.anchor_retention is None for r in results)


def test_onboard_seeds_preference_and_sets_anchor(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="onboard-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=8,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "onboard",
        policy="linucb",
        candidate_pool=len(catalog),
        seed=8,
        max_showings=10,
    )

    results = run_rounds(recommender, user, rounds=2, onboard=True)

    # Onboarding is one learning step, then one per ranking.
    assert results[-1].interaction_count == 3
    assert all(r.anchor_retention is not None for r in results)


def test_onboard_and_explicit_anchor_are_exclusive(
    catalog: ProductCatalog, tmp_path
) -> None:
    user = SyntheticUser(
        user_id="onboard-2",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=9,
    )
    recommender = build_recommender(
        catalog,
        tmp_path / "both",
        policy="linucb",
        candidate_pool=len(catalog),
        seed=9,
        max_showings=10,
    )

    with pytest.raises(ValueError, match="either onboard"):
        run_rounds(
            recommender,
            user,
            rounds=1,
            onboard=True,
            retention_anchor=catalog.embeddings[0],
        )
