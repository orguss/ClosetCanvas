"""Assemble a Recommender with JSON-file storage from its configs."""

from pathlib import Path

from closet_canvas.catalog import ProductCatalog
from closet_canvas.recommendation.adapters.storage import (
    RecommenderStorage,
    StorageConfig,
)
from closet_canvas.recommendation.application.recommender import Recommender
from closet_canvas.recommendation.domain.config import (
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
)
from closet_canvas.recommendation.domain.feedback import FeedbackProcessor
from closet_canvas.recommendation.domain.policies import (
    BTUCBPolicy,
    GreedyPolicy,
    LinUCBPolicy,
    RandomPolicy,
)
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.slate import SlateBuilder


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
