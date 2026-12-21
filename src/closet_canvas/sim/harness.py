"""Drive a synthetic user through the recommender and record per-round outcomes."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from closet_canvas.catalog import ProductCatalog
from closet_canvas.kernel import (
    validate_nonnegative_integer,
    validate_path,
    validate_positive_integer,
)
from closet_canvas.rl_recommender.config import (
    FeedbackConfig,
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
    StorageConfig,
)
from closet_canvas.rl_recommender.evaluation import (
    anchor_retention,
    anchor_threshold,
    calculate_pairwise_accuracy,
    calculate_regret,
    mean_cosine_to,
)
from closet_canvas.rl_recommender.feedback import FeedbackProcessor
from closet_canvas.rl_recommender.onboarding import (
    PICK_COUNT,
    TEMPLATE_SIZE,
    select_template,
)
from closet_canvas.rl_recommender.policies import (
    BTUCBPolicy,
    GreedyPolicy,
    LinUCBPolicy,
    RandomPolicy,
)
from closet_canvas.rl_recommender.preference import PreferenceEstimator
from closet_canvas.rl_recommender.recommender import Recommender
from closet_canvas.rl_recommender.slate import SlateBuilder
from closet_canvas.rl_recommender.storage import RecommenderStorage
from closet_canvas.rl_recommender.types import RankingFeedback
from closet_canvas.sim.personas import SyntheticUser

DEFAULT_POLICY = PolicyConfig().name
DEFAULT_EXPLORATION = PolicyConfig().exploration_coefficient
DEFAULT_SLATE_SIZE = SlateConfig().size
DEFAULT_CANDIDATE_POOL = SlateConfig().candidate_pool_size
DEFAULT_SEED = 0
MIN_SLATE_SIZE = FeedbackConfig().minimum_ranked_items


PROBE_SIZE = 200


@dataclass(frozen=True, slots=True)
class RoundResult:
    round: int
    ndcg: float
    tau: float
    recovery_cosine: float
    interaction_count: int
    regret: float
    mean_utility: float
    pairwise_accuracy: float
    shown_product_ids: tuple[str, ...]
    ranked_product_ids: tuple[str, ...] = ()
    # Share of shown items within the anchor threshold; None without an anchor.
    anchor_retention: float | None = None
    # Mean cosine of this slate to the previous round's top-ranked item; None in round 1.
    drift: float | None = None

    @property
    def unchanged(self) -> bool:
        """True when the user's ranking equals the displayed order (no change)."""
        return self.ranked_product_ids == self.shown_product_ids


# Chosen by scripts/sweep_repeat_penalty.py under the rule in docs/adr/0007.
DEFAULT_REPEAT_PENALTY = 0.5


def validate_recommender_configs(
    *,
    policy: str,
    slate_size: int,
    candidate_pool: int,
    exploration: float,
    exploration_rate: float = 0.0,
    temperature: float = 0.0,
    diversity_weight: float = 0.15,
    repeat_penalty: float = DEFAULT_REPEAT_PENALTY,
    max_showings: int = 2,
    pool_strata: int = 1,
    exposure_penalty: float = 0.0,
    slate_method: str = "mmr",
) -> tuple[PolicyConfig, SlateConfig]:
    validated_slate_size = validate_positive_integer(slate_size, "slate_size")
    if validated_slate_size < MIN_SLATE_SIZE:
        raise ValueError(
            f"slate_size must be at least {MIN_SLATE_SIZE} "
            "to produce valid ranking feedback."
        )
    policy_config = PolicyConfig(name=policy, exploration_coefficient=exploration)
    slate_config = SlateConfig(
        size=validated_slate_size,
        candidate_pool_size=candidate_pool,
        exploration_rate=exploration_rate,
        temperature=temperature,
        diversity_weight=diversity_weight,
        repeat_penalty=repeat_penalty,
        max_showings=max_showings,
        pool_strata=pool_strata,
        exposure_penalty=exposure_penalty,
        slate_method=slate_method,
    )
    return policy_config, slate_config


def build_recommender_from_configs(
    catalog: ProductCatalog,
    storage_dir: Path,
    *,
    policy_config: PolicyConfig,
    slate_config: SlateConfig,
    seed: int,
    preference_config: PreferenceConfig | None = None,
) -> Recommender:
    if policy_config.name == "linucb":
        policy_instance = LinUCBPolicy(policy_config)
    elif policy_config.name == "btucb":
        policy_instance = BTUCBPolicy(policy_config)
    elif policy_config.name == "greedy":
        policy_instance = GreedyPolicy()
    else:
        policy_instance = RandomPolicy(seed=seed)

    return Recommender(
        catalog=catalog,
        preference_estimator=PreferenceEstimator(preference_config),
        feedback_processor=FeedbackProcessor(),
        policy=policy_instance,
        slate_builder=SlateBuilder(slate_config, seed=seed),
        storage=RecommenderStorage(StorageConfig(directory=storage_dir)),
        seed=seed,
    )


def build_recommender(
    catalog: ProductCatalog,
    storage_dir: str | Path,
    *,
    policy: str = DEFAULT_POLICY,
    slate_size: int = DEFAULT_SLATE_SIZE,
    candidate_pool: int = DEFAULT_CANDIDATE_POOL,
    seed: int = DEFAULT_SEED,
    exploration: float = DEFAULT_EXPLORATION,
    preference_config: PreferenceConfig | None = None,
    exploration_rate: float = 0.0,
    temperature: float = 0.0,
    diversity_weight: float = 0.15,
    repeat_penalty: float = DEFAULT_REPEAT_PENALTY,
    max_showings: int = 2,
    pool_strata: int = 1,
    exposure_penalty: float = 0.0,
    slate_method: str = "mmr",
) -> Recommender:
    validated_storage = validate_path(storage_dir, "storage_dir")
    validated_seed = validate_nonnegative_integer(seed, "seed")
    policy_config, slate_config = validate_recommender_configs(
        policy=policy,
        slate_size=slate_size,
        candidate_pool=candidate_pool,
        exploration=exploration,
        exploration_rate=exploration_rate,
        temperature=temperature,
        diversity_weight=diversity_weight,
        repeat_penalty=repeat_penalty,
        max_showings=max_showings,
        pool_strata=pool_strata,
        exposure_penalty=exposure_penalty,
        slate_method=slate_method,
    )
    return build_recommender_from_configs(
        catalog,
        validated_storage,
        policy_config=policy_config,
        slate_config=slate_config,
        seed=validated_seed,
        preference_config=preference_config,
    )


def onboard_user(recommender: Recommender, user: SyntheticUser) -> np.ndarray:
    """Run the onboarding step for a synthetic user and return the picks centroid.

    The template is the section's fixed 9-product template (as in the app). Picks are
    the user's three highest true utilities on it. That is an oracle choice, so it is
    an upper bound on onboarding quality (see ADR 0010).
    """
    catalog = recommender.catalog
    eligible = {
        product_id: catalog.get_embedding(product_id)
        for product_id in catalog.product_ids
        if user.department is None
        or ProductCatalog.matches_department(
            catalog.get_metadata(product_id), user.department
        )
    }
    template = select_template(eligible, size=TEMPLATE_SIZE)
    utilities = user.utilities(
        catalog.get_embeddings(template),
        user.bias_for(catalog, template),
    )
    order = np.argsort(-utilities, kind="stable")
    picks = tuple(template[index] for index in order[:PICK_COUNT])

    recommender.onboard(user.user_id, template, picks)
    return catalog.get_embeddings(picks).mean(axis=0)


def execute_rounds(
    recommender: Recommender,
    user: SyntheticUser,
    *,
    rounds: int,
    on_round: Callable[[RoundResult], None] | None = None,
    retention_anchor: np.ndarray | None = None,
    onboard: bool = False,
) -> tuple[RoundResult, ...]:
    """Run ``rounds`` recommend-rank-learn cycles for one synthetic user.

    ``on_round`` is called after each round with its result (for live progress).
    ``retention_anchor`` (the stated preference) enables ``anchor_retention``; without
    it that field is None. ``onboard=True`` runs onboarding first and uses its picks
    centroid as the anchor, so the two options cannot be combined.

    Cold-start protocol: a new user starts with a zero preference vector, so the
    first slate is a seeded random pool (see ``Recommender.build_candidate_pool``).
    An existing user's stored state is resumed.
    """
    if onboard:
        if retention_anchor is not None:
            raise ValueError("pass either onboard or retention_anchor, not both")
        retention_anchor = onboard_user(recommender, user)

    catalog = recommender.catalog
    # Fixed probe set: the first PROBE_SIZE catalog items, scored once per run.
    probe_ids = tuple(catalog.product_ids[:PROBE_SIZE])
    probe_embeddings = catalog.get_embeddings(probe_ids)
    probe_truth = user.utilities(probe_embeddings, user.bias_for(catalog, probe_ids))

    threshold = (
        None
        if retention_anchor is None
        else anchor_threshold(catalog.embeddings, retention_anchor)
    )
    previous_top: np.ndarray | None = None

    results: list[RoundResult] = []
    for index in range(rounds):
        slate = recommender.recommend(user.user_id, department=user.department)
        items = tuple(item.product_id for item in slate.items)
        embeddings = catalog.get_embeddings(items)
        bias = user.bias_for(catalog, items)
        ranked = user.rank(items, embeddings=embeddings, bias=bias)
        retention = (
            None
            if threshold is None
            else anchor_retention(embeddings, retention_anchor, threshold)
        )
        drift = (
            None if previous_top is None else mean_cosine_to(embeddings, previous_top)
        )
        # Regret reference: the best item in the whole catalog for this user at
        # this round. It does not depend on the policy's candidate pool, so
        # regret is comparable across policies. Shown items are indexed into the
        # same vector, so shown utilities never exceed the reference.
        reference_utilities = user.utilities(
            catalog.embeddings,
            user.bias_for(catalog, catalog.product_ids),
        )
        utilities = reference_utilities[
            [catalog.get_embedding_index(product_id) for product_id in items]
        ]
        feedback = RankingFeedback(
            recommendation_id=slate.recommendation_id,
            user_id=user.user_id,
            ranked_product_ids=ranked,
        )
        # Learning metrics describe the model the slate was built from (decision
        # time), so they are held out from this round's feedback, like the Play page.
        prior = slate.decision_state
        if prior is None:
            raise RuntimeError("slate is missing its decision-time state")
        learned_scores = probe_embeddings @ np.asarray(
            prior.preference, dtype=np.float64
        )
        state = recommender.process_feedback(feedback)
        results.append(
            RoundResult(
                round=index + 1,
                ndcg=_slate_ndcg(utilities),
                tau=_kendall_tau(utilities),
                recovery_cosine=user.recovery_cosine(prior.preference),
                interaction_count=state.interaction_count,
                regret=calculate_regret(
                    best_pool=float(reference_utilities.max()),
                    best_shown=float(utilities.max()),
                ),
                mean_utility=float(utilities.mean()),
                pairwise_accuracy=calculate_pairwise_accuracy(
                    learned_scores, probe_truth
                ),
                shown_product_ids=items,
                ranked_product_ids=ranked,
                anchor_retention=retention,
                drift=drift,
            )
        )
        previous_top = catalog.get_embeddings((ranked[0],))[0]
        if on_round is not None:
            on_round(results[-1])
        user.step()

    return tuple(results)


def run_rounds(
    recommender: Recommender,
    user: SyntheticUser,
    *,
    rounds: int,
    on_round: Callable[[RoundResult], None] | None = None,
    retention_anchor: np.ndarray | None = None,
    onboard: bool = False,
) -> tuple[RoundResult, ...]:
    validated_rounds = validate_positive_integer(rounds, "rounds")
    dimension = recommender.catalog.embeddings.shape[1]
    if user.anchors.shape[1] != dimension:
        raise ValueError(
            f"user anchor dimension ({user.anchors.shape[1]}) must match "
            f"catalog embedding dimension ({dimension})."
        )
    min_ranked = recommender.feedback_processor.config.minimum_ranked_items
    if recommender.slate_builder.config.size < min_ranked:
        raise ValueError(
            f"recommender slate size ({recommender.slate_builder.config.size}) "
            f"must be at least minimum_ranked_items ({min_ranked})."
        )
    eligible = recommender.catalog.get_candidates(department=user.department)
    if len(eligible) < min_ranked:
        raise ValueError(
            f"at least {min_ranked} eligible items are required to produce "
            "valid ranking feedback."
        )
    return execute_rounds(
        recommender,
        user,
        rounds=validated_rounds,
        on_round=on_round,
        retention_anchor=retention_anchor,
        onboard=onboard,
    )


def _slate_ndcg(utilities: np.ndarray) -> float:
    gains = (np.asarray(utilities, dtype=np.float64) + 1.0) / 2.0
    ideal = np.sort(gains)[::-1]
    actual_dcg = _dcg(gains)
    ideal_dcg = _dcg(ideal)
    if ideal_dcg == 0.0:
        return 0.0
    return float(actual_dcg / ideal_dcg)


def _kendall_tau(utilities: np.ndarray) -> float:
    values = np.asarray(utilities, dtype=np.float64)
    total_pairs = len(values) * (len(values) - 1) // 2
    concordant = 0
    discordant = 0
    for first in range(len(values) - 1):
        for second in range(first + 1, len(values)):
            difference = values[first] - values[second]
            if difference > 0.0:
                concordant += 1
            elif difference < 0.0:
                discordant += 1

    untied = concordant + discordant
    if untied == 0:
        return 0.0
    return float((concordant - discordant) / math.sqrt(total_pairs * untied))


def _dcg(gains: np.ndarray) -> float:
    return float(
        sum(
            gain / math.log2(position + 2)
            for position, gain in enumerate(gains.tolist())
        )
    )
