"""sessions, slates and rankings"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "sessions",
        sa.Column("session_id", sa.Text(), nullable=False),
        sa.Column("arm", sa.Text(), nullable=False),
        sa.Column("display_order", sa.Text(), nullable=False),
        sa.Column("department", sa.Text(), nullable=True),
        sa.Column("onboarding_template", sa.ARRAY(sa.Text()), nullable=True),
        sa.Column("onboarding_picks", sa.ARRAY(sa.Text()), nullable=True),
        sa.Column("round_count", sa.Integer(), nullable=False),
        sa.Column("consecutive_no_change", sa.Integer(), nullable=False),
        sa.Column("stop_reason", sa.Text(), nullable=True),
        sa.Column("survey_score", sa.SmallInteger(), nullable=True),
        sa.Column("preference", sa.ARRAY(sa.Double()), nullable=True),
        sa.Column("prior", sa.ARRAY(sa.Double()), nullable=True),
        sa.Column(
            "interaction_count", sa.Integer(), server_default="0", nullable=False
        ),
        sa.Column("preference_updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("policy_name", sa.Text(), nullable=False),
        sa.Column("policy_version", sa.Text(), nullable=True),
        sa.Column("policy_state", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "survey_score BETWEEN 1 AND 5", name=op.f("ck_sessions_survey_score_range")
        ),
        sa.PrimaryKeyConstraint("session_id", name=op.f("pk_sessions")),
    )
    op.create_table(
        "slates",
        sa.Column("recommendation_id", sa.Text(), nullable=False),
        sa.Column("session_id", sa.Text(), nullable=False),
        sa.Column("policy_name", sa.Text(), nullable=False),
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column("candidate_product_ids", sa.ARRAY(sa.Text()), nullable=False),
        sa.Column("propensity", sa.Double(), nullable=True),
        sa.Column("temperature", sa.Double(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ranked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("round_number", sa.Integer(), nullable=True),
        sa.Column("no_change", sa.Boolean(), nullable=True),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.session_id"],
            name=op.f("fk_slates_session_id_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("recommendation_id", name=op.f("pk_slates")),
    )
    op.create_index(op.f("ix_slates_session_id"), "slates", ["session_id"])
    op.create_index(
        "uq_slates_unranked",
        "slates",
        ["session_id"],
        unique=True,
        postgresql_where=sa.text("ranked_at IS NULL"),
    )
    op.create_table(
        "slate_items",
        sa.Column("recommendation_id", sa.Text(), nullable=False),
        sa.Column("product_id", sa.Text(), nullable=False),
        sa.Column("model_position", sa.SmallInteger(), nullable=False),
        sa.Column("displayed_position", sa.SmallInteger(), nullable=False),
        sa.Column("ranked_position", sa.SmallInteger(), nullable=True),
        sa.Column("expected_reward", sa.Double(), nullable=True),
        sa.Column("uncertainty", sa.Double(), nullable=True),
        sa.Column("selection_probability", sa.Double(), nullable=True),
        sa.ForeignKeyConstraint(
            ["product_id"],
            ["products.product_id"],
            name=op.f("fk_slate_items_product_id_products"),
        ),
        sa.ForeignKeyConstraint(
            ["recommendation_id"],
            ["slates.recommendation_id"],
            name=op.f("fk_slate_items_recommendation_id_slates"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "recommendation_id", "product_id", name=op.f("pk_slate_items")
        ),
    )


def downgrade() -> None:
    op.drop_table("slate_items")
    op.drop_table("slates")
    op.drop_table("sessions")
