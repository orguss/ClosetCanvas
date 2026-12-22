"""Sessions, slates and rankings in Postgres."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import (
    ARRAY,
    Boolean,
    CheckConstraint,
    Column,
    Connection,
    DateTime,
    Double,
    Engine,
    ForeignKey,
    Index,
    Integer,
    RowMapping,
    SmallInteger,
    Table,
    Text,
    bindparam,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, aggregate_order_by

from closet_canvas.platform import metadata
from closet_canvas.recommendation.application.ports import UnknownSessionError
from closet_canvas.recommendation.domain.session import (
    HIGHEST_SURVEY_SCORE,
    LOWEST_SURVEY_SCORE,
    Session,
)
from closet_canvas.recommendation.domain.settling import SessionProgress
from closet_canvas.recommendation.domain.types import (
    Interaction,
    PolicyDecision,
    RankingFeedback,
    RecommendationItem,
    RecommendationSlate,
    UserPreferenceState,
)

sessions = Table(
    "sessions",
    metadata,
    Column("session_id", Text, primary_key=True),
    Column("arm", Text, nullable=False),
    Column("display_order", Text, nullable=False),
    Column("department", Text),
    Column("onboarding_template", ARRAY(Text)),
    Column("onboarding_picks", ARRAY(Text)),
    Column("round_count", Integer, nullable=False),
    Column("consecutive_no_change", Integer, nullable=False),
    Column("stop_reason", Text),
    Column("survey_score", SmallInteger),
    Column("preference", ARRAY(Double)),
    Column("prior", ARRAY(Double)),
    Column("interaction_count", Integer, nullable=False, server_default="0"),
    Column("preference_updated_at", DateTime(timezone=True)),
    Column("policy_name", Text, nullable=False),
    Column("policy_version", Text),
    Column("policy_state", JSONB),
    Column(
        "created_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column("ended_at", DateTime(timezone=True)),
    CheckConstraint(
        f"survey_score BETWEEN {LOWEST_SURVEY_SCORE} AND {HIGHEST_SURVEY_SCORE}",
        name="survey_score_range",
    ),
)

slates = Table(
    "slates",
    metadata,
    Column("recommendation_id", Text, primary_key=True),
    Column(
        "session_id",
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("policy_name", Text, nullable=False),
    Column("policy_version", Text, nullable=False),
    Column("candidate_product_ids", ARRAY(Text), nullable=False),
    Column("propensity", Double),
    Column("temperature", Double),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("ranked_at", DateTime(timezone=True)),
    Column("round_number", Integer),
    Column("no_change", Boolean),
)
# A session has one unranked slate at a time.
Index(
    "uq_slates_unranked",
    slates.c.session_id,
    unique=True,
    postgresql_where=slates.c.ranked_at.is_(None),
)

slate_items = Table(
    "slate_items",
    metadata,
    Column(
        "recommendation_id",
        ForeignKey("slates.recommendation_id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("product_id", ForeignKey("products.product_id"), primary_key=True),
    # The policy's order, the order on screen, and the user's order.
    Column("model_position", SmallInteger, nullable=False),
    Column("displayed_position", SmallInteger, nullable=False),
    Column("ranked_position", SmallInteger),
    Column("expected_reward", Double),
    Column("uncertainty", Double),
    Column("selection_probability", Double),
)


class PostgresSessions:
    """The live app's SessionStore."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create(self, session: Session) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                insert(sessions).values(
                    session_id=session.session_id,
                    arm=session.arm,
                    display_order=session.display_order,
                    policy_name=session.policy_name,
                    department=session.department,
                    onboarding_template=session.onboarding_template,
                    onboarding_picks=session.onboarding_picks,
                    **_progress_values(session.progress),
                )
            )

    @contextmanager
    def open(self, session_id: str) -> Iterator["PostgresOpenSession"]:
        with self._engine.begin() as connection:
            row = (
                connection.execute(
                    select(sessions)
                    .where(sessions.c.session_id == session_id)
                    .with_for_update()
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise UnknownSessionError(session_id)
            yield PostgresOpenSession(connection, row)

    def delete(self, session_id: str) -> None:
        with self._engine.begin() as connection:
            deleted = connection.execute(
                delete(sessions).where(sessions.c.session_id == session_id)
            )
        if deleted.rowcount == 0:
            raise UnknownSessionError(session_id)


class PostgresOpenSession:
    """A locked session row and its slates, inside one transaction."""

    def __init__(self, connection: Connection, row: RowMapping) -> None:
        self._connection = connection
        self._row: dict[str, Any] = dict(row)

    @property
    def session(self) -> Session:
        row = self._row
        return Session(
            session_id=row["session_id"],
            arm=row["arm"],
            display_order=row["display_order"],
            policy_name=row["policy_name"],
            department=row["department"],
            onboarding_template=_optional_tuple(row["onboarding_template"]),
            onboarding_picks=_optional_tuple(row["onboarding_picks"]),
            progress=SessionProgress(
                rounds=row["round_count"],
                consecutive_no_change=row["consecutive_no_change"],
                stop_reason=row["stop_reason"],
            ),
            ended=row["ended_at"] is not None,
        )

    def save_picks(self, picks: tuple[str, ...]) -> None:
        self._update(onboarding_picks=list(picks))

    def record_round(
        self, recommendation_id: str, progress: SessionProgress, no_change: bool
    ) -> None:
        self._connection.execute(
            update(slates)
            .where(slates.c.recommendation_id == recommendation_id)
            .values(round_number=progress.rounds, no_change=no_change)
        )
        self._update(**_progress_values(progress))

    def discard_slate(self, recommendation_id: str) -> None:
        self._connection.execute(
            delete(slates).where(slates.c.recommendation_id == recommendation_id)
        )

    def end(self, progress: SessionProgress, survey_score: int | None) -> None:
        self._update(
            **_progress_values(progress),
            survey_score=survey_score,
            ended_at=func.now(),
        )

    def load_preference_state(self, user_id: str) -> UserPreferenceState | None:
        row = self._row
        if row["preference"] is None:
            return None
        return UserPreferenceState(
            user_id=user_id,
            preference=tuple(row["preference"]),
            interaction_count=row["interaction_count"],
            updated_at=row["preference_updated_at"],
            prior=_optional_tuple(row["prior"]),
        )

    def save_preference_state(self, state: UserPreferenceState) -> None:
        self._update(
            preference=_optional_list(state.preference),
            prior=_optional_list(state.prior),
            interaction_count=state.interaction_count,
            preference_updated_at=state.updated_at,
        )

    def load_policy_state(
        self, policy_name: str, policy_version: str
    ) -> Mapping[str, Any] | None:
        row = self._row
        if (row["policy_name"], row["policy_version"]) != (policy_name, policy_version):
            return None
        return row["policy_state"]

    def save_policy_state(
        self, policy_name: str, policy_version: str, state: Mapping[str, Any]
    ) -> None:
        self._update(
            policy_name=policy_name,
            policy_version=policy_version,
            policy_state=dict(state),
        )

    def save_slate(self, slate: RecommendationSlate, interaction: Interaction) -> None:
        self._connection.execute(
            insert(slates).values(
                recommendation_id=slate.recommendation_id,
                session_id=self._row["session_id"],
                policy_name=slate.policy_name,
                policy_version=slate.policy_version,
                candidate_product_ids=list(slate.candidate_product_ids),
                propensity=slate.propensity,
                temperature=slate.temperature,
                created_at=slate.created_at,
            )
        )
        displayed = interaction.displayed_product_ids
        decisions = {decision.product_id: decision for decision in slate.decisions}
        self._connection.execute(
            insert(slate_items),
            [
                {
                    "recommendation_id": slate.recommendation_id,
                    "product_id": item.product_id,
                    "model_position": item.position,
                    "displayed_position": displayed.index(item.product_id),
                    "expected_reward": decision and decision.expected_reward,
                    "uncertainty": decision and decision.uncertainty,
                    "selection_probability": decision
                    and decision.selection_probability,
                }
                for item in slate.items
                for decision in [decisions.get(item.product_id)]
            ],
        )

    def load_recommendation_slate(
        self, recommendation_id: str
    ) -> RecommendationSlate | None:
        for row, items in self._slates(recommendation_id):
            ordered = sorted(items, key=lambda item: item["model_position"])
            return RecommendationSlate(
                recommendation_id=row["recommendation_id"],
                user_id=row["session_id"],
                items=tuple(
                    RecommendationItem(item["product_id"], item["model_position"])
                    for item in ordered
                ),
                policy_name=row["policy_name"],
                policy_version=row["policy_version"],
                decisions=tuple(
                    PolicyDecision(
                        product_id=item["product_id"],
                        position=item["model_position"],
                        expected_reward=item["expected_reward"],
                        uncertainty=item["uncertainty"],
                        selection_probability=item["selection_probability"],
                    )
                    for item in ordered
                ),
                created_at=row["created_at"],
                # Taste changes only when the one unranked slate is ranked, so until
                # then the taste the slate was built from is the session's current one.
                decision_state=(
                    self.load_preference_state(row["session_id"])
                    if row["ranked_at"] is None
                    else None
                ),
                candidate_product_ids=tuple(row["candidate_product_ids"]),
                propensity=row["propensity"],
                temperature=row["temperature"],
            )
        return None

    def load_interaction(self, recommendation_id: str) -> Interaction | None:
        for row, items in self._slates(recommendation_id):
            return _interaction(row, items)
        return None

    def list_interactions(self, user_id: str) -> tuple[Interaction, ...]:  # noqa: ARG002
        return tuple(_interaction(row, items) for row, items in self._slates())

    def load_feedback(self, recommendation_id: str) -> RankingFeedback | None:
        for row, items in self._slates(recommendation_id):
            if row["ranked_at"] is None:
                return None
            return RankingFeedback(
                recommendation_id=recommendation_id,
                user_id=row["session_id"],
                ranked_product_ids=_product_ids(items, "ranked_position"),
                submitted_at=row["ranked_at"],
            )
        return None

    def save_feedback_update(
        self,
        feedback: RankingFeedback,
        preference_state: UserPreferenceState,
        policy_name: str,
        policy_version: str,
        policy_state: Mapping[str, Any],
    ) -> None:
        self._connection.execute(
            update(slates)
            .where(slates.c.recommendation_id == feedback.recommendation_id)
            .values(ranked_at=feedback.submitted_at)
        )
        self._connection.execute(
            update(slate_items)
            .where(
                slate_items.c.recommendation_id == feedback.recommendation_id,
                slate_items.c.product_id == bindparam("ranked_product_id"),
            )
            .values(ranked_position=bindparam("position")),
            [
                {"ranked_product_id": product_id, "position": position}
                for position, product_id in enumerate(feedback.ranked_product_ids)
            ],
        )
        self.save_preference_state(preference_state)
        self.save_policy_state(policy_name, policy_version, policy_state)

    def _update(self, **values: Any) -> None:
        row = (
            self._connection.execute(
                update(sessions)
                .where(sessions.c.session_id == self._row["session_id"])
                .values(**values)
                .returning(*(sessions.c[name] for name in values))
            )
            .mappings()
            .one()
        )
        self._row.update(row)

    def _slates(
        self, recommendation_id: str | None = None
    ) -> list[tuple[RowMapping, list[RowMapping]]]:
        """This session's slates with their items, oldest first."""
        query = select(slates).where(slates.c.session_id == self._row["session_id"])
        if recommendation_id is not None:
            query = query.where(slates.c.recommendation_id == recommendation_id)
        rows = (
            self._connection.execute(
                query.order_by(slates.c.created_at, slates.c.recommendation_id)
            )
            .mappings()
            .all()
        )
        items: dict[str, list[RowMapping]] = {
            row["recommendation_id"]: [] for row in rows
        }
        for item in self._connection.execute(
            select(slate_items).where(slate_items.c.recommendation_id.in_(items))
        ).mappings():
            items[item["recommendation_id"]].append(item)
        return [(row, items[row["recommendation_id"]]) for row in rows]


def read_rounds(engine: Engine) -> list[dict[str, Any]]:
    """Every ranked round with its session's arm, for the pilot analysis."""
    in_order = {
        name: func.array_agg(aggregate_order_by(slate_items.c.product_id, position))
        for name, position in (
            ("displayed_product_ids", slate_items.c.displayed_position),
            ("ranked_product_ids", slate_items.c.ranked_position),
        )
    }
    query = (
        select(
            sessions.c.session_id,
            sessions.c.arm,
            sessions.c.display_order,
            slates.c.round_number.label("round"),
            slates.c.no_change,
            slates.c.ranked_at.label("timestamp"),
            *(column.label(name) for name, column in in_order.items()),
        )
        .join_from(sessions, slates)
        .join(slate_items)
        .where(slates.c.round_number.is_not(None))
        .group_by(sessions.c.session_id, slates.c.recommendation_id)
        .order_by(sessions.c.session_id, slates.c.round_number)
    )
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(query).mappings()]


def read_surveys(engine: Engine) -> list[dict[str, Any]]:
    """Every survey score with its session's arm, for the pilot analysis."""
    query = select(
        sessions.c.survey_score.label("score"),
        sessions.c.arm,
        sessions.c.ended_at.label("timestamp"),
    ).where(sessions.c.survey_score.is_not(None))
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(query).mappings()]


def _progress_values(progress: SessionProgress) -> dict[str, Any]:
    return {
        "round_count": progress.rounds,
        "consecutive_no_change": progress.consecutive_no_change,
        "stop_reason": progress.stop_reason,
    }


def _interaction(row: RowMapping, items: list[RowMapping]) -> Interaction:
    created_at: datetime = row["created_at"]
    return Interaction(
        recommendation_id=row["recommendation_id"],
        user_id=row["session_id"],
        displayed_product_ids=_product_ids(items, "displayed_position"),
        policy_name=row["policy_name"],
        policy_version=row["policy_version"],
        displayed_at=created_at,
    )


def _product_ids(items: list[RowMapping], position: str) -> tuple[str, ...]:
    return tuple(
        item["product_id"] for item in sorted(items, key=lambda item: item[position])
    )


def _optional_tuple(values: list | None) -> tuple | None:
    return None if values is None else tuple(values)


def _optional_list(values: tuple | None) -> list | None:
    return None if values is None else list(values)
