"""The session service: one recommendation session per visit.

Every operation on a session opens it in the store, which locks it. The changes are
saved together, or not at all when the operation raises.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from closet_canvas.catalog import ProductCatalog
from closet_canvas.platform import get_logger
from closet_canvas.recommendation.application.factory import (
    build_recommender_from_configs,
)
from closet_canvas.recommendation.application.ports import (
    OpenSession,
    SessionStore,
    UnknownSessionError,
)
from closet_canvas.recommendation.application.recommender import (
    EligibleCatalogExhaustedError,
    Recommender,
)
from closet_canvas.recommendation.application.settings import RecommenderSettings
from closet_canvas.recommendation.domain.arms import (
    LEARNED,
    assign_arm,
    assign_display_order,
)
from closet_canvas.recommendation.domain.config import (
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
)
from closet_canvas.recommendation.domain.onboarding import (
    PICK_COUNT,
    TEMPLATE_SIZE,
    select_template,
)
from closet_canvas.recommendation.domain.session import Session
from closet_canvas.recommendation.domain.settling import is_no_change
from closet_canvas.recommendation.domain.types import Interaction, RankingFeedback

IMAGE_URL_PREFIX = "/static/images"
# Session and slate IDs are uuid4().hex. Anything else cannot exist, so it is a 404.
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_log = get_logger()


class RecommenderServiceError(Exception):
    """Base class for service errors that the HTTP layer maps to status codes."""


class NotFoundError(RecommenderServiceError):
    """A session, slate or product does not exist."""


class ConflictCode(StrEnum):
    """Why the session's state refuses a request. The UI acts on these values."""

    SESSION_STOPPED = "session_stopped"
    NO_PRODUCTS_LEFT = "no_products_left"
    SLATE_REPLACED = "slate_replaced"
    ALREADY_RANKED = "already_ranked"
    DEPARTMENT_FIXED = "department_fixed"
    ONBOARDING_REQUIRED = "onboarding_required"
    ONBOARDING_NOT_PENDING = "onboarding_not_pending"
    ALREADY_PICKED = "already_picked"


class ConflictError(RecommenderServiceError):
    """The session's state refuses the request."""

    def __init__(self, code: ConflictCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class InvalidRankingError(RecommenderServiceError):
    """The ranking is not a permutation of the displayed products."""


class InvalidRequestError(RecommenderServiceError):
    """The request is well-formed but refers to something the catalog does not have."""


@dataclass(frozen=True, slots=True)
class SlateView:
    recommendation_id: str
    round_number: int
    product_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RankingResult:
    state: str
    no_change: bool
    round_count: int
    stop_reason: str | None
    duplicate: bool


@dataclass(frozen=True, slots=True)
class SessionView:
    session_id: str
    state: str
    round_count: int
    consecutive_no_change: int
    stop_reason: str | None
    pending: SlateView | None = field(default=None)
    department: str | None = field(default=None)
    onboarding_required: bool = field(default=False)
    ended: bool = field(default=False)


class RecommenderService:
    """Serve sessions from a catalog in memory and a session store."""

    def __init__(
        self,
        *,
        catalog: ProductCatalog,
        settings: RecommenderSettings,
        sessions: SessionStore,
        salt: bytes,
    ) -> None:
        self.catalog = catalog
        self.settings = settings
        self.sessions = sessions
        self.image_dir = Path(settings.image_dir)
        self._salt = salt
        # Retired products stay in the catalog because stored slates refer to them.
        self._active_ids = tuple(
            product_id
            for product_id in catalog.product_ids
            if catalog.get_metadata(product_id).get("active", True)
        )
        self._departments = frozenset(
            department
            for product_id in self._active_ids
            if (department := catalog.get_metadata(product_id).get("department"))
        )

    def _recommender(self, opened: OpenSession) -> Recommender:
        s = self.settings
        return build_recommender_from_configs(
            self.catalog,
            opened,
            policy_config=PolicyConfig(
                name=opened.session.policy_name,
                exploration_coefficient=s.exploration,
            ),
            slate_config=SlateConfig(
                size=s.slate_size,
                candidate_pool_size=s.candidate_pool_size,
                temperature=s.temperature,
                exploration_rate=s.exploration_rate,
                diversity_weight=s.diversity_weight,
                repeat_penalty=s.repeat_penalty,
                max_showings=s.max_showings,
            ),
            seed=s.seed,
            preference_config=PreferenceConfig(variant=s.preference_variant),
        )

    @contextmanager
    def _open(self, session_id: str) -> Iterator[OpenSession]:
        if not _HEX_ID.fullmatch(session_id):
            raise NotFoundError("unknown session")
        try:
            with self.sessions.open(session_id) as opened:
                yield opened
        except UnknownSessionError as exc:
            raise NotFoundError("unknown session") from exc

    def _log_id(self, session_id: str) -> str:
        """A keyed hash for request logs, where the ID itself would grant access."""
        digest = hmac.new(self._salt, session_id.encode("utf-8"), hashlib.sha256)
        return digest.hexdigest()[:32]

    # Public operations ---------------------------------------------------

    def _check_department(self, department: str | None) -> None:
        if department is not None and department not in self._departments:
            raise InvalidRequestError(f"unknown department: {department}")

    def _onboarding_template(self, department: str | None) -> tuple[str, ...]:
        """Distinct products spread over the embedding space, within the department."""
        eligible: dict[str, Any] = {}
        for product_id in self._active_ids:
            if department is not None and not ProductCatalog.matches_department(
                self.catalog.get_metadata(product_id), department
            ):
                continue
            if self.image_url(product_id) is None:
                continue
            eligible[product_id] = self.catalog.get_embedding(product_id)
        if len(eligible) < TEMPLATE_SIZE:
            raise InvalidRequestError("too few products with images for onboarding")
        return select_template(eligible, size=TEMPLATE_SIZE)

    def create_session(
        self,
        department: str | None = None,
        onboard: bool = False,
    ) -> str:
        """Start a session. ``department`` filters every slate (None means no filter)."""
        self._check_department(department)
        session_id = uuid.uuid4().hex
        arm = assign_arm(session_id, self._salt, self.settings.arm_mode)
        self.sessions.create(
            Session(
                session_id=session_id,
                arm=arm,
                display_order=assign_display_order(
                    session_id, self._salt, self.settings.display_order
                ),
                policy_name=self.settings.policy if arm == LEARNED else "random",
                department=department,
                onboarding_template=(
                    self._onboarding_template(department) if onboard else None
                ),
            )
        )
        _log.info("session_created", extra={"session_hash": self._log_id(session_id)})
        return session_id

    def get_session(self, session_id: str) -> SessionView:
        with self._open(session_id) as opened:
            session = opened.session
            pending = self._pending_slate(opened)
        return SessionView(
            session_id=session_id,
            state=session.progress.state,
            round_count=session.progress.rounds,
            consecutive_no_change=session.progress.consecutive_no_change,
            stop_reason=session.progress.stop_reason,
            pending=pending,
            department=session.department,
            onboarding_required=session.needs_onboarding,
            ended=session.ended,
        )

    def _pending_slate(self, opened: OpenSession) -> SlateView | None:
        """The unranked slate, unless a newer policy version replaced its policy.

        A policy learns only from slates of its own version, so such a slate cannot
        be ranked. It is discarded and the next request builds another.
        """
        interactions = opened.list_interactions(user_id=opened.session.session_id)
        if not interactions:
            return None
        latest = interactions[-1]
        if opened.load_feedback(latest.recommendation_id) is not None:
            return None
        if latest.policy_version != self._recommender(opened).policy.version:
            opened.discard_slate(latest.recommendation_id)
            return None
        return _slate_view(opened, latest)

    def create_slate(self, session_id: str, department: str | None) -> SlateView:
        """Return the unranked slate if one is pending, otherwise build a new one.

        The department is fixed when the session starts. A request may repeat it,
        but may not change it.
        """
        self._check_department(department)
        with self._open(session_id) as opened:
            session = opened.session
            if department is not None and department != session.department:
                raise ConflictError(
                    ConflictCode.DEPARTMENT_FIXED,
                    "the department is fixed when the session starts",
                )
            if session.progress.stop_reason is not None:
                raise ConflictError(ConflictCode.SESSION_STOPPED, "session has stopped")
            if session.needs_onboarding:
                raise ConflictError(
                    ConflictCode.ONBOARDING_REQUIRED,
                    "pick the onboarding products first",
                )
            pending = self._pending_slate(opened)
            if pending is not None:
                return pending
            try:
                slate = self._recommender(opened).recommend(
                    session_id,
                    product_ids=self._active_ids,
                    department=session.department,
                    display_order=session.display_order,
                )
            except EligibleCatalogExhaustedError as exc:
                raise ConflictError(
                    ConflictCode.NO_PRODUCTS_LEFT,
                    "no eligible products remain; stop the session",
                ) from exc
            interaction = opened.load_interaction(slate.recommendation_id)
            if interaction is None:
                raise RecommenderServiceError("slate was saved without its products")
            return _slate_view(opened, interaction)

    def get_onboarding(self, session_id: str) -> tuple[dict[str, Any], ...]:
        """Return the onboarding template for a session that still needs it."""
        with self._open(session_id) as opened:
            session = opened.session
        if not session.needs_onboarding:
            raise ConflictError(
                ConflictCode.ONBOARDING_NOT_PENDING,
                "no onboarding is pending for this session",
            )
        return tuple(self.product(pid) for pid in session.onboarding_template)

    def submit_onboarding(self, session_id: str, picked: tuple[str, ...]) -> None:
        """Seed the preference from the user's picks. Repeating the same picks is a no-op."""
        with self._open(session_id) as opened:
            session = opened.session
            template = session.onboarding_template
            if template is None:
                raise ConflictError(
                    ConflictCode.ONBOARDING_NOT_PENDING,
                    "onboarding is not enabled for this session",
                )
            if session.onboarding_picks is not None:
                if session.onboarding_picks == picked:
                    return
                raise ConflictError(
                    ConflictCode.ALREADY_PICKED,
                    "onboarding already submitted with other picks",
                )
            if session.progress.stop_reason is not None:
                raise ConflictError(ConflictCode.SESSION_STOPPED, "session has stopped")
            if len(picked) != PICK_COUNT or len(set(picked)) != PICK_COUNT:
                raise InvalidRequestError(
                    f"pick exactly {PICK_COUNT} distinct products"
                )
            if not set(picked).issubset(template):
                raise InvalidRequestError(
                    "picks must come from the onboarding template"
                )
            self._recommender(opened).onboard(session_id, template, picked)
            opened.save_picks(picked)

    def submit_ranking(
        self,
        session_id: str,
        recommendation_id: str,
        ranked_product_ids: tuple[str, ...],
    ) -> RankingResult:
        """Record a ranking and learn from it. Resubmits are idempotent."""
        with self._open(session_id) as opened:
            progress = opened.session.progress
            interaction = opened.load_interaction(recommendation_id)
            if interaction is None:
                raise NotFoundError("unknown slate")

            displayed = interaction.displayed_product_ids
            no_change = is_no_change(displayed, ranked_product_ids)
            existing = opened.load_feedback(recommendation_id)
            if existing is not None:
                if existing.ranked_product_ids != ranked_product_ids:
                    raise ConflictError(
                        ConflictCode.ALREADY_RANKED,
                        "feedback already submitted with another ranking",
                    )
                return RankingResult(
                    state=progress.state,
                    no_change=no_change,
                    round_count=progress.rounds,
                    stop_reason=progress.stop_reason,
                    duplicate=True,
                )

            if progress.stop_reason is not None:
                raise ConflictError(ConflictCode.SESSION_STOPPED, "session has stopped")
            if sorted(ranked_product_ids) != sorted(displayed):
                raise InvalidRankingError(
                    "ranking must contain each displayed product exactly once"
                )
            recommender = self._recommender(opened)
            if interaction.policy_version != recommender.policy.version:
                raise ConflictError(
                    ConflictCode.SLATE_REPLACED,
                    "this slate was replaced; load the current one",
                )

            recommender.process_feedback(
                RankingFeedback(
                    recommendation_id=recommendation_id,
                    user_id=session_id,
                    ranked_product_ids=ranked_product_ids,
                )
            )
            progress = progress.record_ranking(no_change)
            opened.record_round(recommendation_id, progress, no_change)

        _log.info(
            "ranking_submitted",
            extra={
                "session_hash": self._log_id(session_id),
                "round": progress.rounds,
                "no_change": no_change,
                "state": progress.state,
            },
        )
        return RankingResult(
            state=progress.state,
            no_change=no_change,
            round_count=progress.rounds,
            stop_reason=progress.stop_reason,
            duplicate=False,
        )

    def picks(self, session_id: str) -> list[dict[str, Any]]:
        """Return the user's ranking of the most recent ranked slate (empty if none)."""
        with self._open(session_id) as opened:
            for interaction in reversed(opened.list_interactions(user_id=session_id)):
                feedback = opened.load_feedback(interaction.recommendation_id)
                if feedback is not None:
                    return [self.product(pid) for pid in feedback.ranked_product_ids]
        return []

    def stop(self, session_id: str, survey_score: int | None) -> None:
        """End the session and keep its data. Repeating it changes nothing."""
        with self._open(session_id) as opened:
            session = opened.session
            if session.ended:
                return
            progress = session.progress
            if progress.stop_reason is None:
                progress = progress.stop()
            opened.end(progress, survey_score)
        _log.info(
            "session_stopped",
            extra={
                "session_hash": self._log_id(session_id),
                "reason": progress.stop_reason,
                "round": progress.rounds,
            },
        )

    def delete_session(self, session_id: str) -> None:
        """Delete everything stored about a session."""
        if not _HEX_ID.fullmatch(session_id):
            raise NotFoundError("unknown session")
        try:
            self.sessions.delete(session_id)
        except UnknownSessionError as exc:
            raise NotFoundError("unknown session") from exc
        _log.info("session_deleted", extra={"session_hash": self._log_id(session_id)})

    # Catalog -------------------------------------------------------------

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

    def image_url(self, product_id: str) -> str | None:
        if not (self.image_dir / f"{product_id}.jpg").is_file():
            return None
        return f"{IMAGE_URL_PREFIX}/{product_id}.jpg"


def _slate_view(opened: OpenSession, interaction: Interaction) -> SlateView:
    return SlateView(
        recommendation_id=interaction.recommendation_id,
        round_number=opened.session.progress.rounds + 1,
        product_ids=interaction.displayed_product_ids,
    )
