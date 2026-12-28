"""Add versioned archive decisions and aggregate run logs."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0005_intelligent_retention"
down_revision = "0004_retention_outbox"
branch_labels = None
depends_on = None


def upgrade() -> None:
    data = sa.JSON().with_variant(JSONB, "postgresql")
    table = "article_retention_decisions"
    op.create_table(
        table,
        sa.Column(
            "article_id",
            sa.Uuid(),
            sa.ForeignKey("articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("importance_score", sa.SmallInteger()),
        sa.Column("retention_tier", sa.String(24), nullable=False),
        sa.Column("score_breakdown", data, nullable=False),
        sa.Column("decision_reasons", data, nullable=False),
        sa.Column("retain_until", sa.DateTime(timezone=True)),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("policy_version", sa.String(40), nullable=False),
        sa.Column("is_cluster_representative", sa.Boolean(), nullable=False),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True)),
        sa.Column("sync_status", sa.String(16), nullable=False),
        sa.Column("finalized", sa.Boolean(), nullable=False),
        sa.CheckConstraint("importance_score BETWEEN 0 AND 100", name="ck_importance_score"),
    )
    for col in ("importance_score", "retention_tier", "retain_until", "sync_status"):
        op.create_index(f"ix_{table}_{col}", table, [col])
    op.create_table(
        "retention_logs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("policy_version", sa.String(40), nullable=False),
        sa.Column("kind", sa.String(24), nullable=False),
        sa.Column("checkpoint", sa.String(64), unique=True),
        sa.Column("totals", data, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("retention_logs")
    op.drop_table("article_retention_decisions")
