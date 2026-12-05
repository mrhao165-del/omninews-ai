"""Add nullable event_embedding (1024-d float32 bytes) to articles for P2.3 clustering.

Revision ID: 0003_article_event_emb
Revises: 0002_align_schema_spec
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003_article_event_emb"
down_revision: str | Sequence[str] | None = "0002_align_schema_spec"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("articles", sa.Column("event_embedding", sa.LargeBinary(), nullable=True))


def downgrade() -> None:
    op.drop_column("articles", "event_embedding")
