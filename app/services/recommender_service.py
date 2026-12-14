"""Application service around the recommender: users, slates, rankings and history."""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.recommender_settings import RecommenderSettings
from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import (
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
)
from closet_canvas.rl_recommender.evaluation import calculate_pairwise_accuracy
from closet_canvas.rl_recommender.recommender import Recommender
from closet_canvas.rl_recommender.types import (
    RankingFeedback,
    RecommendationSlate,
    UserPreferenceState,
)
from closet_canvas.sim.experiment import load_catalog
from closet_canvas.sim.harness import build_recommender_from_configs

IMAGE_URL_PREFIX = "/static/images"
# User and slate IDs are uuid4().hex; anything else cannot exist, so it is a 404, not a storage error.
_HEX_ID = re.compile(r"[0-9a-f]{32}")


class RecommenderServiceError(Exception):
    """Base class for service errors that the HTTP layer maps to status codes."""


class NotFoundError(RecommenderServiceError):
    """A user, slate or product does not exist."""


class ConflictError(RecommenderServiceError):
    """Feedback was already submitted with a different ranking, or is in flight."""


class InvalidRankingError(RecommenderServiceError):
    """The ranking is not a permutation of the displayed products."""


class InvalidRequestError(RecommenderServiceError):
    """The request is well-formed but refers to something the catalog does not have."""


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    round_count: int
    duplicate: bool


def _check_hex_id(value: str, kind: str) -> None:
    if not _HEX_ID.fullmatch(value):
        raise NotFoundError(f"unknown {kind}")


class RecommenderService:
    """Serialize recommender operations behind one lock.

    Storage is JSON on one process, so requests are serialized here.
    """

    def __init__(
        self,
        *,
        catalog: ProductCatalog,
        recommender: Recommender,
        image_dir: Path,
        seed: int,
    ) -> None:
        self.catalog = catalog
        self._departments = frozenset(
            department
            for product_id in catalog.product_ids
            if (department := catalog.get_metadata(product_id).get("department"))
        )
        self.recommender = recommender
        self.storage = recommender.storage
        self.image_dir = image_dir
        self._display_rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._map: list[dict[str, Any]] | None = None

    @classmethod
    def from_settings(cls, settings: RecommenderSettings) -> RecommenderService:
        catalog = load_catalog(settings.catalog_dir)
        recommender = build_recommender_from_configs(
            catalog,
            settings.storage_dir,
            policy_config=PolicyConfig(
                name=settings.policy,
                exploration_coefficient=settings.exploration,
            ),
            slate_config=SlateConfig(
                size=settings.slate_size,
                candidate_pool_size=settings.candidate_pool_size,
                temperature=settings.temperature,
                exploration_rate=settings.exploration_rate,
                diversity_weight=settings.diversity_weight,
            ),
            seed=settings.seed,
            preference_config=PreferenceConfig(variant=settings.preference_variant),
        )
        return cls(
            catalog=catalog,
            recommender=recommender,
            image_dir=settings.image_dir,
            seed=settings.seed,
        )

    def create_user(self) -> str:
        user_id = uuid.uuid4().hex
        with self._lock:
            state = self.recommender.get_user_state(
                user_id=user_id,
                embedding_dimension=self.catalog.embeddings.shape[1],
            )
            self.storage.save_preference_state(state)
        return user_id

    def user_state(self, user_id: str) -> UserPreferenceState:
        _check_hex_id(user_id, "user")
        state = self.storage.load_preference_state(user_id)
        if state is None:
            raise NotFoundError("unknown user")
        return state

    def recommend(
        self,
        user_id: str,
        department: str | None,
    ) -> tuple[RecommendationSlate, tuple[str, ...]]:
        """Return the slate and the display order (logged on the interaction)."""
        self.user_state(user_id)
        if department is not None and department not in self._departments:
            raise InvalidRequestError(f"unknown department: {department}")
        with self._lock:
            display_seed = int(self._display_rng.integers(0, 2**31))
            slate = self.recommender.recommend(
                user_id,
                department=department,
                display_seed=display_seed,
            )
            interaction = self.storage.load_interaction(slate.recommendation_id)
        if interaction is None:
            raise RecommenderServiceError("slate was saved without an interaction")
        return slate, interaction.displayed_product_ids

    def submit_ranking(
        self,
        user_id: str,
        recommendation_id: str,
        ranked_product_ids: tuple[str, ...],
    ) -> SubmissionResult:
        """Record a ranking. Resubmitting the same ranking is idempotent."""
        _check_hex_id(recommendation_id, "slate")
        slate = self.storage.load_recommendation_slate(recommendation_id)
        interaction = self.storage.load_interaction(recommendation_id)
        if slate is None or interaction is None or slate.user_id != user_id:
            raise NotFoundError("unknown slate")

        with self._lock:
            existing = self.storage.load_feedback(recommendation_id)
            if existing is not None:
                if tuple(existing.ranked_product_ids) != ranked_product_ids:
                    raise ConflictError(
                        "feedback already submitted with another ranking"
                    )
                return SubmissionResult(
                    round_count=self.user_state(user_id).interaction_count,
                    duplicate=True,
                )

            displayed = interaction.displayed_product_ids
            if len(ranked_product_ids) != len(displayed) or set(
                ranked_product_ids
            ) != set(displayed):
                raise InvalidRankingError(
                    "ranking must contain each displayed product exactly once"
                )

            try:
                state = self.recommender.process_feedback(
                    RankingFeedback(
                        recommendation_id=recommendation_id,
                        user_id=user_id,
                        ranked_product_ids=ranked_product_ids,
                    )
                )
            except ValueError as exc:
                message = str(exc)
                if message.startswith(("Feedback is already", "Feedback has already")):
                    raise ConflictError(message) from exc
                raise

        return SubmissionResult(round_count=state.interaction_count, duplicate=False)

    def history(self, user_id: str) -> list[dict[str, Any]]:
        self.user_state(user_id)
        rounds = []
        for interaction in self.storage.list_interactions(user_id=user_id):
            feedback = self.storage.load_feedback(interaction.recommendation_id)
            rounds.append(
                {
                    "recommendation_id": interaction.recommendation_id,
                    "displayed_product_ids": list(interaction.displayed_product_ids),
                    "ranked_product_ids": (
                        list(feedback.ranked_product_ids) if feedback else None
                    ),
                }
            )
        return rounds

    def product(self, product_id: str) -> dict[str, Any]:
        if product_id not in self.catalog:
            raise NotFoundError("unknown product")
        metadata = self.catalog.get_metadata(product_id)
        return {
            "product_id": product_id,
            "title": metadata.get("title"),
            "clothing_type": metadata.get("clothing_type"),
            "department": metadata.get("department"),
            "image_url": self.image_url(product_id),
        }

    def catalog_map(self) -> list[dict[str, Any]]:
        """Return 2-D PCA coordinates for every item, computed once."""
        if self._map is None:
            self._map = self._build_map()
        return self._map

    def _build_map(self) -> list[dict[str, Any]]:
        embeddings = np.asarray(self.catalog.embeddings, dtype=np.float64)
        centered = embeddings - embeddings.mean(axis=0)
        _, _, components = np.linalg.svd(centered, full_matrices=False)
        coordinates = centered @ components[:2].T
        items = []
        for index, product_id in enumerate(self.catalog.product_ids):
            metadata = self.catalog.get_metadata(product_id)
            items.append(
                {
                    "product_id": product_id,
                    "x": float(coordinates[index, 0]),
                    "y": float(coordinates[index, 1]),
                    "department": metadata.get("department"),
                    "clothing_type": metadata.get("clothing_type"),
                }
            )
        return items

    def top_picks(self, user_id: str, k: int = 5) -> dict[str, Any]:
        """Top-k catalog items by the current preference, and by the preference
        one update earlier (decision time of the second slate). ``earlier`` is None
        until the user has ranked at least one slate.
        """
        state = self.user_state(user_id)
        history = self.history(user_id)
        earlier = None
        if len(history) >= 2:
            slate = self.storage.load_recommendation_slate(
                history[1]["recommendation_id"]
            )
            earlier = self._top_by_preference(slate.decision_state.preference, k)
        return {
            "current": self._top_by_preference(state.preference, k),
            "earlier": earlier,
        }

    def _top_by_preference(self, preference: Any, k: int) -> list[dict[str, Any]]:
        scores = self.catalog.embeddings @ np.asarray(preference, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.product(self.catalog.product_ids[index]) for index in order]

    def progress(self, user_id: str) -> dict[str, Any]:
        """Prequential metrics: predict each slate's order before its update.

        The prediction uses the preference stored with the slate (decision time),
        so it never sees that slate's ranking.
        """
        self.user_state(user_id)
        rounds = []
        for index, entry in enumerate(self.history(user_id), start=1):
            ranked = entry["ranked_product_ids"]
            if ranked is None:
                continue
            slate = self.storage.load_recommendation_slate(entry["recommendation_id"])
            preference = np.asarray(slate.decision_state.preference, dtype=np.float64)
            scores = [
                float(preference @ self.catalog.get_embedding(product_id))
                for product_id in ranked
            ]
            # Ranked first means most preferred: higher truth value for earlier items.
            truth = [float(len(ranked) - position) for position in range(len(ranked))]
            rounds.append(
                {
                    "round": index,
                    "recommendation_id": entry["recommendation_id"],
                    "kendall_tau": _kendall_tau(scores, truth),
                    "pairwise_accuracy": calculate_pairwise_accuracy(scores, truth),
                }
            )
        return {"user_id": user_id, "rounds": rounds}

    def image_url(self, product_id: str) -> str | None:
        reference = self.catalog.get_image_reference(product_id, self.image_dir)
        if reference is None:
            return None
        if isinstance(reference, Path):
            return f"{IMAGE_URL_PREFIX}/{product_id}.jpg"
        return str(reference)


def _kendall_tau(scores: list[float], truth: list[float]) -> float:
    """Kendall tau-a between predicted scores and truth; ties count as zero."""
    concordant = discordant = 0
    count = len(scores)
    for first in range(count - 1):
        for second in range(first + 1, count):
            product = (scores[first] - scores[second]) * (truth[first] - truth[second])
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1
    pairs = count * (count - 1) / 2
    return (concordant - discordant) / pairs if pairs else 0.0
