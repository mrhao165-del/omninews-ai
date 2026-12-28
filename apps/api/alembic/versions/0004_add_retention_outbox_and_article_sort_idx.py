"""Add retention_outbox table and deterministic article feed sort index.

Revision ID: 0004_retention_outbox
Revises: 0003_article_event_emb
Create Date: 2026-12-28 00:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004_retention_outbox"
down_revision: str | None = "0003_article_event_emb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "retention_outbox",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("article_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column(
            "status",
            sa.String(length=24),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column(
            "attempt_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.String(length=300), nullable=True),
        sa.CheckConstraint("status IN ('pending', 'completed')", name="ck_retention_outbox_status"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("article_id", name="uq_retention_outbox_article_id"),
    )
    op.create_index(
        "idx_retention_outbox_status_updated",
        "retention_outbox",
        ["status", "updated_at"],
        unique=False,
    )
    op.create_index(
        "idx_articles_published_id_desc",
        "articles",
        [sa.text("published_at DESC"), sa.text("id DESC")],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("idx_articles_published_id_desc", table_name="articles")
    op.drop_index("idx_retention_outbox_status_updated", table_name="retention_outbox")
    op.drop_table("retention_outbox")
