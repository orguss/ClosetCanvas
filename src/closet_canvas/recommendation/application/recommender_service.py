"""Local session service: one recommendation session per browser visit.

A session is one directory under ``session_dir``. Stop deletes that directory.
Session data is never read across sessions, so a request costs the same at any
number of sessions. Only the anonymized evaluation log outlives a session.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import shutil
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from closet_canvas.catalog import ProductCatalog, load_catalog
from closet_canvas.platform import get_logger
from closet_canvas.recommendation.adapters.evaluation_log import EvaluationLog
from closet_canvas.recommendation.adapters.factory import build_recommender_from_configs
from closet_canvas.recommendation.adapters.storage import (
    RecommenderStorage,
    StorageConfig,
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
from closet_canvas.recommendation.domain.settling import (
    USER_STOP,
    SessionProgress,
    is_no_change,
)
from closet_canvas.recommendation.domain.types import Interaction, RankingFeedback

IMAGE_URL_PREFIX = "/static/images"
SESSION_META_FILE = "session.json"
SESSION_RECORD_TYPE = "session"
# Session and slate IDs are uuid4().hex. Anything else cannot exist, so it is a 404.
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_log = get_logger()


class RecommenderServiceError(Exception):
    """Base class for service errors that the HTTP layer maps to status codes."""


class NotFoundError(RecommenderServiceError):
    """A session, slate or product does not exist."""


class ConflictError(RecommenderServiceError):
    """The request conflicts with the session state (stopped, or a different ranking)."""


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


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _check_session_id(value: str) -> None:
    if not _HEX_ID.fullmatch(value):
        raise NotFoundError("unknown session")


class RecommenderService:
    """Serve sessions. Requests are serialized behind one lock (single process)."""

    def __init__(
        self,
        *,
        catalog: ProductCatalog,
        settings: RecommenderSettings,
        evaluation: EvaluationLog,
        arm_salt: bytes,
    ) -> None:
        self.catalog = catalog
        self.settings = settings
        self.session_root = Path(settings.session_dir)
        self.image_dir = Path(settings.image_dir)
        self.evaluation = evaluation
        self._salt = arm_salt
        self._lock = threading.Lock()
        self._departments = frozenset(
            department
            for product_id in catalog.product_ids
            if (department := catalog.get_metadata(product_id).get("department"))
        )

    @classmethod
    def from_settings(cls, settings: RecommenderSettings) -> RecommenderService:
        salt = secrets.token_bytes(32)
        return cls(
            catalog=load_catalog(settings.catalog_dir),
            settings=settings,
            evaluation=EvaluationLog(settings.evaluation_dir, salt=salt),
            arm_salt=salt,
        )

    # Session storage -----------------------------------------------------

    def clear_sessions(self) -> None:
        """Delete all session data. Called at startup and shutdown (A1)."""
        evaluation_dir = Path(self.settings.evaluation_dir).resolve()
        root = self.session_root.resolve()
        if root == evaluation_dir or root in evaluation_dir.parents:
            raise RuntimeError("session_dir must not contain the evaluation log.")
        # Empty the root rather than delete it: a container user may own the
        # root but not its parent, so removing the root itself can fail.
        self.session_root.mkdir(parents=True, exist_ok=True)
        for child in self.session_root.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()

    def _session_dir(self, session_id: str) -> Path:
        _check_session_id(session_id)
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        return self.session_root / digest

    def _storage(self, session_dir: Path) -> RecommenderStorage:
        return RecommenderStorage(StorageConfig(directory=session_dir))

    def _recommender(self, session_dir: Path, arm: str) -> Recommender:
        s = self.settings
        policy_name = s.policy if arm == LEARNED else "random"
        return build_recommender_from_configs(
            self.catalog,
            session_dir,
            policy_config=PolicyConfig(
                name=policy_name,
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

    def _meta(self, session_dir: Path) -> dict[str, Any]:
        meta = self._storage(session_dir).read_record(
            session_dir / SESSION_META_FILE, SESSION_RECORD_TYPE
        )
        if meta is None:
            raise NotFoundError("unknown session")
        return meta

    def _load(self, session_id: str) -> tuple[Path, str, SessionProgress]:
        """Return (directory, arm, progress) for an existing session."""
        session_dir = self._session_dir(session_id)
        meta = self._meta(session_dir)
        progress = SessionProgress(
            rounds=meta["rounds"],
            consecutive_no_change=meta["consecutive_no_change"],
            stop_reason=meta["stop_reason"],
        )
        return session_dir, meta["arm"], progress

    def _save(
        self,
        session_dir: Path,
        arm: str,
        progress: SessionProgress,
        created_at: str,
        **profile: Any,
    ) -> None:
        """Write session meta. Profile fields (department, onboarding) are kept unless given."""
        storage = self._storage(session_dir)
        path = session_dir / SESSION_META_FILE
        existing = storage.read_record(path, SESSION_RECORD_TYPE) or {}
        record = {
            **existing,
            "arm": arm,
            "rounds": progress.rounds,
            "consecutive_no_change": progress.consecutive_no_change,
            "stop_reason": progress.stop_reason,
            "created_at": created_at,
            **profile,
        }
        storage.write_record(path, SESSION_RECORD_TYPE, record)

    def _hash(self, session_id: str) -> str:
        return self.evaluation.session_hash(session_id)

    def _recorded(self, session_dir: Path) -> frozenset[str]:
        """Recommendation IDs whose ranking is counted in the progress and logged."""
        return frozenset(self._meta(session_dir).get("recorded", ()))

    def _record_ranked_rounds(
        self,
        session_id: str,
        session_dir: Path,
        arm: str,
        progress: SessionProgress,
    ) -> SessionProgress:
        """Count and log every ranked slate not yet recorded, oldest first.

        Feedback is saved before its round is counted and logged, so a failed log
        write (for example an unwritable evaluation directory) leaves a ranked
        slate unrecorded. The next ranking, slate or stop records it.
        """
        storage = self._storage(session_dir)
        recorded = self._recorded(session_dir)
        shown_before: set[str] = set()
        for interaction in storage.list_interactions(user_id=session_id):
            recommendation_id = interaction.recommendation_id
            feedback = storage.load_feedback(recommendation_id)
            if feedback is not None and recommendation_id not in recorded:
                progress = self._record_round(
                    session_id,
                    session_dir,
                    arm,
                    progress,
                    interaction=interaction,
                    ranked_product_ids=feedback.ranked_product_ids,
                    shown_before=shown_before,
                )
            shown_before.update(interaction.displayed_product_ids)
        return progress

    def _record_round(
        self,
        session_id: str,
        session_dir: Path,
        arm: str,
        progress: SessionProgress,
        *,
        interaction: Interaction,
        ranked_product_ids: tuple[str, ...],
        shown_before: set[str],
    ) -> SessionProgress:
        """Count one ranked slate, log it, then mark it recorded in the session meta.

        The log is written first: if the meta write then fails, the round is
        logged again on the next attempt, which ``analyze_pilot.py`` deduplicates.
        """
        storage = self._storage(session_dir)
        meta = self._meta(session_dir)
        slate = storage.load_recommendation_slate(interaction.recommendation_id)
        if slate is None:
            raise RecommenderServiceError("ranked slate is missing its stored record")
        displayed = interaction.displayed_product_ids
        no_change = is_no_change(displayed, ranked_product_ids)
        progress = progress.record_ranking(no_change)
        predicted = {d.product_id: d.expected_reward for d in slate.decisions}
        self.evaluation.append_round(
            session_id=session_id,
            arm=arm,
            policy_name=slate.policy_name,
            policy_version=slate.policy_version,
            round_number=progress.rounds,
            displayed_product_ids=displayed,
            ranked_product_ids=ranked_product_ids,
            predicted_scores=[predicted.get(pid, 0.0) for pid in displayed],
            no_change=no_change,
            pool_size=len(slate.candidate_product_ids),
            repeat_count=sum(1 for pid in displayed if pid in shown_before),
            preference=slate.decision_state.preference,
            stop_reason=progress.stop_reason,
            timestamp=_now(),
            display_order=meta.get("display_order", "model"),
            temperature=slate.temperature,
        )
        self._save(
            session_dir,
            arm,
            progress,
            meta["created_at"],
            recorded=[*meta.get("recorded", ()), interaction.recommendation_id],
        )
        return progress

    # Public operations ---------------------------------------------------

    def _check_department(self, department: str | None) -> None:
        if department is not None and department not in self._departments:
            raise InvalidRequestError(f"unknown department: {department}")

    def _onboarding_template(self, department: str | None) -> tuple[str, ...]:
        """Distinct products spread over the embedding space, within the department."""
        eligible: dict[str, Any] = {}
        for product_id in self.catalog.product_ids:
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
        template = self._onboarding_template(department) if onboard else ()
        session_id = uuid.uuid4().hex
        arm = assign_arm(session_id, self._salt, self.settings.arm_mode)
        display_order = assign_display_order(
            session_id, self._salt, self.settings.display_order
        )
        session_dir = self._session_dir(session_id)
        with self._lock:
            session_dir.mkdir(parents=True, exist_ok=False)
            recommender = self._recommender(session_dir, arm)
            state = recommender.get_user_state(
                user_id=session_id,
                embedding_dimension=self.catalog.embeddings.shape[1],
            )
            recommender.storage.save_preference_state(state)
            self._save(
                session_dir,
                arm,
                SessionProgress(),
                _now(),
                department=department,
                onboard=onboard,
                template=list(template),
                onboarded=False,
                onboarding_picks=None,
                display_order=display_order,
            )
        _log.info("session_created", extra={"session_hash": self._hash(session_id)})
        return session_id

    def get_session(self, session_id: str) -> SessionView:
        with self._lock:
            session_dir, _arm, progress = self._load(session_id)
            meta = self._meta(session_dir)
            pending = self._pending_slate(session_dir, session_id, progress)
        return SessionView(
            session_id=session_id,
            state=progress.state,
            round_count=progress.rounds,
            consecutive_no_change=progress.consecutive_no_change,
            stop_reason=progress.stop_reason,
            pending=pending,
            department=meta.get("department"),
            onboarding_required=_needs_onboarding(meta),
        )

    def _pending_slate(
        self,
        session_dir: Path,
        session_id: str,
        progress: SessionProgress,
    ) -> SlateView | None:
        pending = self._storage(session_dir).list_pending_interactions(
            user_id=session_id
        )
        if not pending:
            return None
        interaction = pending[-1]
        return SlateView(
            recommendation_id=interaction.recommendation_id,
            round_number=progress.rounds + 1,
            product_ids=interaction.displayed_product_ids,
        )

    def create_slate(self, session_id: str, department: str | None) -> SlateView:
        """Return the unranked slate if one is pending, otherwise build a new one.

        The department is fixed when the session starts. A request may repeat it,
        but may not change it.
        """
        self._check_department(department)
        with self._lock:
            session_dir, arm, progress = self._load(session_id)
            progress = self._record_ranked_rounds(
                session_id, session_dir, arm, progress
            )
            meta = self._meta(session_dir)
            if department is not None and department != meta.get("department"):
                raise ConflictError("the department is fixed when the session starts")
            if progress.stop_reason is not None:
                raise ConflictError("session has stopped")
            if _needs_onboarding(meta):
                raise ConflictError("pick the onboarding products first")
            pending = self._pending_slate(session_dir, session_id, progress)
            if pending is not None:
                return pending
            recommender = self._recommender(session_dir, arm)
            try:
                slate = recommender.recommend(
                    session_id,
                    department=meta.get("department"),
                    display_order=meta.get("display_order", "model"),
                )
            except EligibleCatalogExhaustedError as exc:
                raise ConflictError(
                    "no eligible products remain; stop the session"
                ) from exc
            interaction = recommender.storage.load_interaction(slate.recommendation_id)
        if interaction is None:
            raise RecommenderServiceError("slate was saved without an interaction")
        return SlateView(
            recommendation_id=slate.recommendation_id,
            round_number=progress.rounds + 1,
            product_ids=interaction.displayed_product_ids,
        )

    def get_onboarding(self, session_id: str) -> tuple[dict[str, Any], ...]:
        """Return the onboarding template for a session that still needs it."""
        with self._lock:
            session_dir, _arm, _progress = self._load(session_id)
            meta = self._meta(session_dir)
            if not _needs_onboarding(meta):
                raise ConflictError("no onboarding is pending for this session")
            template = tuple(meta["template"])
        return tuple(self.product(product_id) for product_id in template)

    def submit_onboarding(self, session_id: str, picked: tuple[str, ...]) -> None:
        """Seed the preference from the user's picks. Repeating the same picks is a no-op."""
        with self._lock:
            session_dir, arm, progress = self._load(session_id)
            storage = self._storage(session_dir)
            meta = self._meta(session_dir)
            if not meta.get("onboard"):
                raise ConflictError("onboarding is not enabled for this session")
            if meta.get("onboarded"):
                if tuple(meta["onboarding_picks"]) == picked:
                    return
                raise ConflictError("onboarding already submitted with other picks")
            if progress.stop_reason is not None:
                raise ConflictError("session has stopped")

            template = tuple(meta["template"])
            if len(picked) != PICK_COUNT or len(set(picked)) != PICK_COUNT:
                raise InvalidRequestError(
                    f"pick exactly {PICK_COUNT} distinct products"
                )
            if not set(picked).issubset(template):
                raise InvalidRequestError(
                    "picks must come from the onboarding template"
                )

            recommender = self._recommender(session_dir, arm)
            recommender.onboard(session_id, template, picked)
            self._save(
                session_dir,
                arm,
                progress,
                _meta_created_at(storage),
                onboarded=True,
                onboarding_picks=list(picked),
            )

    def submit_ranking(
        self,
        session_id: str,
        recommendation_id: str,
        ranked_product_ids: tuple[str, ...],
    ) -> RankingResult:
        """Record a ranking, learn from it, and log the round. Resubmits are idempotent."""
        _check_session_id(recommendation_id)
        with self._lock:
            session_dir, arm, progress = self._load(session_id)
            storage = self._storage(session_dir)
            interaction = storage.load_interaction(recommendation_id)
            if interaction is None or interaction.user_id != session_id:
                raise NotFoundError("unknown slate")

            displayed = interaction.displayed_product_ids
            no_change = is_no_change(displayed, ranked_product_ids)
            existing = storage.load_feedback(recommendation_id)
            if existing is not None:
                if tuple(existing.ranked_product_ids) != ranked_product_ids:
                    raise ConflictError(
                        "feedback already submitted with another ranking"
                    )
                already_recorded = recommendation_id in self._recorded(session_dir)
                progress = self._record_ranked_rounds(
                    session_id, session_dir, arm, progress
                )
                return RankingResult(
                    state=progress.state,
                    no_change=no_change,
                    round_count=progress.rounds,
                    stop_reason=progress.stop_reason,
                    duplicate=already_recorded,
                )

            progress = self._record_ranked_rounds(
                session_id, session_dir, arm, progress
            )
            if progress.stop_reason is not None:
                raise ConflictError("session has stopped")

            if len(ranked_product_ids) != len(displayed) or set(
                ranked_product_ids
            ) != set(displayed):
                raise InvalidRankingError(
                    "ranking must contain each displayed product exactly once"
                )

            recommender = self._recommender(session_dir, arm)
            try:
                recommender.process_feedback(
                    RankingFeedback(
                        recommendation_id=recommendation_id,
                        user_id=session_id,
                        ranked_product_ids=ranked_product_ids,
                    )
                )
            except ValueError as exc:
                message = str(exc)
                if message.startswith(("Feedback is already", "Feedback has already")):
                    raise ConflictError(message) from exc
                raise

            progress = self._record_ranked_rounds(
                session_id, session_dir, arm, progress
            )

        _log.info(
            "ranking_submitted",
            extra={
                "session_hash": self._hash(session_id),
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
        with self._lock:
            session_dir, _arm, _progress = self._load(session_id)
            storage = self._storage(session_dir)
            ranked = [
                interaction
                for interaction in storage.list_interactions(user_id=session_id)
                if storage.load_feedback(interaction.recommendation_id) is not None
            ]
            if not ranked:
                return []
            latest = storage.load_feedback(ranked[-1].recommendation_id)
        return [self.product(product_id) for product_id in latest.ranked_product_ids]

    def stop(self, session_id: str, survey_score: int | None) -> None:
        """End the session: log the stop and survey, then delete its data."""
        with self._lock:
            session_dir, arm, progress = self._load(session_id)
            progress = self._record_ranked_rounds(
                session_id, session_dir, arm, progress
            )
            reason = progress.stop_reason or USER_STOP
            self.evaluation.append_stop(
                session_id=session_id,
                arm=arm,
                rounds=progress.rounds,
                reason=reason,
                timestamp=_now(),
            )
            if survey_score is not None:
                self.evaluation.append_survey(
                    score=survey_score,
                    arm=arm,
                    timestamp=_now(),
                )
            shutil.rmtree(session_dir)
        _log.info(
            "session_stopped",
            extra={
                "session_hash": self._hash(session_id),
                "reason": reason,
                "round": progress.rounds,
            },
        )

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
        reference = self.catalog.get_image_reference(product_id, self.image_dir)
        if reference is None:
            return None
        if isinstance(reference, Path):
            return f"{IMAGE_URL_PREFIX}/{product_id}.jpg"
        return str(reference)


def _needs_onboarding(meta: Mapping[str, Any]) -> bool:
    return bool(meta.get("onboard")) and not meta.get("onboarded")


def _meta_created_at(storage: RecommenderStorage) -> str:
    """Keep the original creation time when the session meta is rewritten."""
    meta = storage.read_record(
        storage.directory / SESSION_META_FILE, SESSION_RECORD_TYPE
    )
    return meta["created_at"] if meta else _now()
