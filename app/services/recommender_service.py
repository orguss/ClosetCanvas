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
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.logging_config import get_logger
from app.recommender_settings import RecommenderSettings
from closet_canvas.rl_recommender.arms import LEARNED, assign_arm
from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import (
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
    StorageConfig,
)
from closet_canvas.rl_recommender.decision_log import EvaluationLog
from closet_canvas.rl_recommender.recommender import (
    EligibleCatalogExhaustedError,
    Recommender,
)
from closet_canvas.rl_recommender.settling import (
    USER_STOP,
    SessionProgress,
    is_no_change,
)
from closet_canvas.rl_recommender.storage import RecommenderStorage
from closet_canvas.rl_recommender.types import RankingFeedback
from closet_canvas.sim.experiment import load_catalog
from closet_canvas.sim.harness import build_recommender_from_configs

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

    def _load(self, session_id: str) -> tuple[Path, str, SessionProgress]:
        """Return (directory, arm, progress) for an existing session."""
        session_dir = self._session_dir(session_id)
        meta = self._storage(session_dir).read_record(
            session_dir / SESSION_META_FILE, SESSION_RECORD_TYPE
        )
        if meta is None:
            raise NotFoundError("unknown session")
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
    ) -> None:
        self._storage(session_dir).write_record(
            session_dir / SESSION_META_FILE,
            SESSION_RECORD_TYPE,
            {
                "arm": arm,
                "rounds": progress.rounds,
                "consecutive_no_change": progress.consecutive_no_change,
                "stop_reason": progress.stop_reason,
                "created_at": created_at,
            },
        )

    def _hash(self, session_id: str) -> str:
        return self.evaluation.session_hash(session_id)

    # Public operations ---------------------------------------------------

    def create_session(self) -> str:
        session_id = uuid.uuid4().hex
        arm = assign_arm(session_id, self._salt, self.settings.arm_mode)
        session_dir = self._session_dir(session_id)
        with self._lock:
            session_dir.mkdir(parents=True, exist_ok=False)
            recommender = self._recommender(session_dir, arm)
            state = recommender.get_user_state(
                user_id=session_id,
                embedding_dimension=self.catalog.embeddings.shape[1],
            )
            recommender.storage.save_preference_state(state)
            self._save(session_dir, arm, SessionProgress(), _now())
        _log.info("session_created", extra={"session_hash": self._hash(session_id)})
        return session_id

    def get_session(self, session_id: str) -> SessionView:
        with self._lock:
            session_dir, _arm, progress = self._load(session_id)
            pending = self._pending_slate(session_dir, session_id, progress)
        return SessionView(
            session_id=session_id,
            state=progress.state,
            round_count=progress.rounds,
            consecutive_no_change=progress.consecutive_no_change,
            stop_reason=progress.stop_reason,
            pending=pending,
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
        """Return the unranked slate if one is pending, otherwise build a new one."""
        if department is not None and department not in self._departments:
            raise InvalidRequestError(f"unknown department: {department}")
        with self._lock:
            session_dir, arm, progress = self._load(session_id)
            if progress.stop_reason is not None:
                raise ConflictError("session has stopped")
            pending = self._pending_slate(session_dir, session_id, progress)
            if pending is not None:
                return pending
            recommender = self._recommender(session_dir, arm)
            try:
                slate = recommender.recommend(session_id, department=department)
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

            existing = storage.load_feedback(recommendation_id)
            if existing is not None:
                if tuple(existing.ranked_product_ids) != ranked_product_ids:
                    raise ConflictError(
                        "feedback already submitted with another ranking"
                    )
                return RankingResult(
                    state=progress.state,
                    no_change=is_no_change(
                        interaction.displayed_product_ids, ranked_product_ids
                    ),
                    round_count=progress.rounds,
                    stop_reason=progress.stop_reason,
                    duplicate=True,
                )

            if progress.stop_reason is not None:
                raise ConflictError("session has stopped")

            displayed = interaction.displayed_product_ids
            if len(ranked_product_ids) != len(displayed) or set(
                ranked_product_ids
            ) != set(displayed):
                raise InvalidRankingError(
                    "ranking must contain each displayed product exactly once"
                )

            recommender = self._recommender(session_dir, arm)
            slate = storage.load_recommendation_slate(recommendation_id)
            shown = recommender.shown_counts(session_id)
            repeat_count = sum(1 for product_id in displayed if shown[product_id] > 1)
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

            no_change = is_no_change(displayed, ranked_product_ids)
            progress = progress.record_ranking(no_change)
            self._save(session_dir, arm, progress, _meta_created_at(storage))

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
                repeat_count=repeat_count,
                preference=slate.decision_state.preference,
                stop_reason=progress.stop_reason,
                timestamp=_now(),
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


def _meta_created_at(storage: RecommenderStorage) -> str:
    """Keep the original creation time when the session meta is rewritten."""
    meta = storage.read_record(
        storage.directory / SESSION_META_FILE, SESSION_RECORD_TYPE
    )
    return meta["created_at"] if meta else _now()
