"""Every table. A change here needs a migration."""

from sqlalchemy import (
    ARRAY,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    SmallInteger,
    Table,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

# Named constraints let a later migration alter or drop them.
metadata = MetaData(
    naming_convention={
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    }
)

products = Table(
    "products",
    metadata,
    Column("product_id", Text, primary_key=True),
    Column("title", Text, nullable=False),
    Column("clothing_type", Text),
    Column("department", Text),
    Column("categories", ARRAY(Text), nullable=False),
    Column("embedding", LargeBinary, nullable=False),
    # Model, revision and dimension. Vectors compare only within one value of this.
    Column("embedding_model", Text, nullable=False),
    # Inactive products are never recommended; stored slates still show them.
    Column("active", Boolean, nullable=False),
    Column(
        "updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
)

LOWEST_SURVEY_SCORE = 1
HIGHEST_SURVEY_SCORE = 5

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
