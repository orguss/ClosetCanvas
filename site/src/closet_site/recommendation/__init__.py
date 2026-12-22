"""Learning a user's taste from ranked slates, and the sessions that serve them."""

from closet_site.recommendation.adapters.http import register_error_handlers, router
from closet_site.recommendation.adapters.memory import InMemoryStorage
from closet_site.recommendation.adapters.postgres import (
    PostgresSessions,
    read_rounds,
    read_surveys,
)
from closet_site.recommendation.application.factory import (
    build_recommender_from_configs,
)
from closet_site.recommendation.application.recommender import Recommender
from closet_site.recommendation.application.recommender_service import (
    IMAGE_URL_PREFIX,
    RecommenderService,
)
from closet_site.recommendation.application.settings import RecommenderSettings
from closet_site.recommendation.domain.config import (
    FeedbackConfig,
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
)
from closet_site.recommendation.domain.feedback import FeedbackProcessor
from closet_site.recommendation.domain.onboarding import (
    PICK_COUNT,
    TEMPLATE_SIZE,
    select_template,
)
from closet_site.recommendation.domain.policies import (
    BTUCBPolicy,
    GreedyPolicy,
    LinUCBPolicy,
    RandomPolicy,
)
from closet_site.recommendation.domain.preference import PreferenceEstimator
from closet_site.recommendation.domain.slate import SlateBuilder
from closet_site.recommendation.domain.types import RankingFeedback

__all__ = [
    "IMAGE_URL_PREFIX",
    "PICK_COUNT",
    "TEMPLATE_SIZE",
    "BTUCBPolicy",
    "FeedbackConfig",
    "FeedbackProcessor",
    "GreedyPolicy",
    "InMemoryStorage",
    "LinUCBPolicy",
    "PolicyConfig",
    "PostgresSessions",
    "PreferenceConfig",
    "PreferenceEstimator",
    "RandomPolicy",
    "RankingFeedback",
    "Recommender",
    "RecommenderService",
    "RecommenderSettings",
    "SlateBuilder",
    "SlateConfig",
    "build_recommender_from_configs",
    "read_rounds",
    "read_surveys",
    "register_error_handlers",
    "router",
    "select_template",
]
