"""Learning a user's taste from ranked slates, and the sessions that serve them."""

from closet_canvas.recommendation.adapters.factory import build_recommender_from_configs
from closet_canvas.recommendation.adapters.http import register_error_handlers, router
from closet_canvas.recommendation.adapters.storage import (
    RecommenderStorage,
    StorageConfig,
)
from closet_canvas.recommendation.application.recommender import Recommender
from closet_canvas.recommendation.application.recommender_service import (
    RecommenderService,
)
from closet_canvas.recommendation.application.settings import RecommenderSettings
from closet_canvas.recommendation.domain.config import (
    FeedbackConfig,
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
)
from closet_canvas.recommendation.domain.feedback import FeedbackProcessor
from closet_canvas.recommendation.domain.onboarding import (
    PICK_COUNT,
    TEMPLATE_SIZE,
    select_template,
)
from closet_canvas.recommendation.domain.policies import (
    BTUCBPolicy,
    GreedyPolicy,
    LinUCBPolicy,
    RandomPolicy,
)
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.slate import SlateBuilder
from closet_canvas.recommendation.domain.types import RankingFeedback

__all__ = [
    "PICK_COUNT",
    "TEMPLATE_SIZE",
    "BTUCBPolicy",
    "FeedbackConfig",
    "FeedbackProcessor",
    "GreedyPolicy",
    "LinUCBPolicy",
    "PolicyConfig",
    "PreferenceConfig",
    "PreferenceEstimator",
    "RandomPolicy",
    "RankingFeedback",
    "Recommender",
    "RecommenderService",
    "RecommenderSettings",
    "RecommenderStorage",
    "SlateBuilder",
    "SlateConfig",
    "StorageConfig",
    "build_recommender_from_configs",
    "register_error_handlers",
    "router",
    "select_template",
]
