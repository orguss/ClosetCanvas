"""Drive a synthetic user through the recommender and record per-round outcomes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import (
    FeedbackConfig,
    PolicyConfig,
    SlateConfig,
    StorageConfig,
    validate_path,
    validate_positive_integer,
)
from closet_canvas.rl_recommender.feedback import FeedbackProcessor
from closet_canvas.rl_recommender.policies import (
    GreedyPolicy,
    LinUCBPolicy,
    RandomPolicy,
)
from closet_canvas.rl_recommender.preference import PreferenceEstimator
from closet_canvas.rl_recommender.recommender import Recommender
from closet_canvas.rl_recommender.slate import SlateBuilder
from closet_canvas.rl_recommender.storage import RecommenderStorage
from closet_canvas.rl_recommender.types import (
    RankingFeedback,
    UserPreferenceState,
    validate_nonnegative_integer,
)
from closet_canvas.sim.personas import SyntheticUser, normalize_rows

DEFAULT_POLICY = PolicyConfig().name
DEFAULT_EXPLORATION = PolicyConfig().exploration_coefficient
DEFAULT_SLATE_SIZE = SlateConfig().size
DEFAULT_CANDIDATE_POOL = SlateConfig().candidate_pool_size
DEFAULT_SEED = 0
MIN_SLATE_SIZE = FeedbackConfig().minimum_ranked_items


@dataclass(frozen=True, slots=True)
class RoundResult:
    round: int
    ndcg: float
    tau: float
    recovery_cosine: float
    interaction_count: int


def validate_recommender_configs(
    *,
    policy: str,
    slate_size: int,
    candidate_pool: int,
    exploration: float,
) -> tuple[PolicyConfig, SlateConfig]:
    validated_slate_size = validate_positive_integer(slate_size, "slate_size")
    if validated_slate_size < MIN_SLATE_SIZE:
        raise ValueError(
            f"slate_size must be at least {MIN_SLATE_SIZE} "
            "to produce valid ranking feedback."
        )
    policy_config = PolicyConfig(name=policy, exploration_coefficient=exploration)
    slate_config = SlateConfig(
        size=validated_slate_size, candidate_pool_size=candidate_pool
    )
    return policy_config, slate_config


def build_recommender_from_configs(
    catalog: ProductCatalog,
    storage_dir: Path,
    *,
    policy_config: PolicyConfig,
    slate_config: SlateConfig,
    seed: int,
) -> Recommender:
    if policy_config.name == "linucb":
        policy_instance = LinUCBPolicy(policy_config)
    elif policy_config.name == "greedy":
        policy_instance = GreedyPolicy()
    else:
        policy_instance = RandomPolicy(seed=seed)

    return Recommender(
        catalog=catalog,
        preference_estimator=PreferenceEstimator(),
        feedback_processor=FeedbackProcessor(),
        policy=policy_instance,
        slate_builder=SlateBuilder(slate_config, seed=seed),
        storage=RecommenderStorage(StorageConfig(directory=storage_dir)),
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
) -> Recommender:
    validated_storage = validate_path(storage_dir, "storage_dir")
    validated_seed = validate_nonnegative_integer(seed, "seed")
    policy_config, slate_config = validate_recommender_configs(
        policy=policy,
        slate_size=slate_size,
        candidate_pool=candidate_pool,
        exploration=exploration,
    )
    return build_recommender_from_configs(
        catalog,
        validated_storage,
        policy_config=policy_config,
        slate_config=slate_config,
        seed=validated_seed,
    )


def execute_rounds(
    recommender: Recommender,
    user: SyntheticUser,
    *,
    rounds: int,
    starter_seed: int | None,
) -> tuple[RoundResult, ...]:
    dimension = recommender.catalog.embeddings.shape[1]
    if starter_seed is not None:
        if recommender.storage.load_preference_state(user.user_id) is not None:
            raise ValueError(
                f"preference state already exists for user {user.user_id!r}; "
                "pass starter_seed=None to resume."
            )
        # Seed a non-zero starter vector because a zero vector triggers unseeded cold-start sampling.
        vector = normalize_rows(
            np.random.default_rng(starter_seed).normal(size=dimension)
        )
        recommender.storage.save_preference_state(
            UserPreferenceState(
                user_id=user.user_id,
                preference=tuple(float(value) for value in vector),
            )
        )

    results: list[RoundResult] = []
    for index in range(rounds):
        slate = recommender.recommend(user.user_id, department=user.department)
        items = tuple(item.product_id for item in slate.items)
        embeddings = recommender.catalog.get_embeddings(items)
        utilities = user.utilities(embeddings)
        feedback = RankingFeedback(
            recommendation_id=slate.recommendation_id,
            user_id=user.user_id,
            ranked_product_ids=user.rank(items, embeddings=embeddings),
        )
        state = recommender.process_feedback(feedback)
        results.append(
            RoundResult(
                round=index,
                ndcg=_slate_ndcg(utilities),
                tau=_kendall_tau(utilities),
                recovery_cosine=user.recovery_cosine(state.preference),
                interaction_count=state.interaction_count,
            )
        )
        user.step()

    return tuple(results)


def run_rounds(
    recommender: Recommender,
    user: SyntheticUser,
    *,
    rounds: int,
    starter_seed: int | None = None,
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
    validated_starter_seed = (
        validate_nonnegative_integer(starter_seed, "starter_seed")
        if starter_seed is not None
        else None
    )
    return execute_rounds(
        recommender,
        user,
        rounds=validated_rounds,
        starter_seed=validated_starter_seed,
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
