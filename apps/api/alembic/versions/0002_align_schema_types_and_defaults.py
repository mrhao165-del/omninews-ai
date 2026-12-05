"""Align PostgreSQL column types, SQL server defaults, and DESC indexes with 02_DATA_AND_NLP_SPEC.

Revision ID: 0002_align_schema_spec
Revises: 0001_phase1_initial
Create Date: 2026-11-27
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_align_schema_spec"
down_revision: str | Sequence[str] | None = "0001_phase1_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    # 1. Align column types (CHAR(64) for SHA-256 content_hash, REAL for float32 scores)
    op.alter_column(
        "articles",
        "content_hash",
        existing_type=sa.String(length=64),
        type_=sa.CHAR(length=64),
        existing_nullable=False,
    )
    op.alter_column(
        "articles",
        "sentiment_score",
        existing_type=sa.Float(),
        type_=sa.REAL(),
        existing_nullable=False,
        server_default=sa.text("0.0"),
    )
    op.alter_column(
        "article_entities",
        "confidence",
        existing_type=sa.Float(),
        type_=sa.REAL(),
        existing_nullable=False,
    )

    # 2. Set SQL-level server defaults matching 02_DATA_AND_NLP_SPEC.md
    op.alter_column("sources", "feed_type", server_default=sa.text("'rss_trafilatura'"))
    op.alter_column("sources", "trust_tier", server_default=sa.text("1"))
    op.alter_column("sources", "poll_interval_minutes", server_default=sa.text("30"))
    op.alter_column("sources", "is_active", server_default=sa.true())
    op.alter_column("sources", "consecutive_failures", server_default=sa.text("0"))

    for col in (
        "vi_article_count",
        "en_article_count",
        "sentiment_pos_count",
        "sentiment_neu_count",
        "sentiment_neg_count",
    ):
        op.alter_column("event_clusters", col, server_default=sa.text("0"))

    op.alter_column("articles", "ingested_at", server_default=sa.func.now())
    op.alter_column("articles", "sentiment_label", server_default=sa.text("'neutral'"))
    op.alter_column("articles", "chunk_count", server_default=sa.text("0"))

    op.alter_column("ingestion_runs", "started_at", server_default=sa.func.now())
    op.alter_column("ingestion_runs", "status", server_default=sa.text("'running'"))
    for col in (
        "sources_attempted",
        "sources_succeeded",
        "candidates_discovered",
        "candidates_fetched",
        "articles_inserted",
        "duplicates_skipped",
        "extraction_failures",
        "rejected_short_or_invalid",
    ):
        op.alter_column("ingestion_runs", col, server_default=sa.text("0"))
    op.alter_column("ingestion_runs", "duration_ms", server_default=sa.text("0.0"))

    if is_pg:
        op.alter_column("event_clusters", "id", server_default=sa.text("gen_random_uuid()"))
        op.alter_column("articles", "id", server_default=sa.text("gen_random_uuid()"))
        op.alter_column("ingestion_runs", "id", server_default=sa.text("gen_random_uuid()"))
        op.alter_column("ingestion_runs", "error_details", server_default=sa.text("'{}'::jsonb"))

    # 3. Recreate timestamp indexes with explicit DESC ordering
    op.drop_index("idx_clusters_last_updated", table_name="event_clusters")
    op.drop_index("idx_clusters_topic", table_name="event_clusters")
    op.create_index(
        "idx_clusters_last_updated", "event_clusters", [sa.text("last_updated_at DESC")]
    )
    op.create_index(
        "idx_clusters_topic",
        "event_clusters",
        ["primary_topic", sa.text("last_updated_at DESC")],
    )

    op.drop_index("idx_articles_published_at", table_name="articles")
    op.drop_index("idx_articles_lang_topic", table_name="articles")
    op.create_index("idx_articles_published_at", "articles", [sa.text("published_at DESC")])
    op.create_index(
        "idx_articles_lang_topic",
        "articles",
        ["lang", "topic", sa.text("published_at DESC")],
    )

    op.drop_index("idx_ingestion_runs_started_at", table_name="ingestion_runs")
    op.create_index("idx_ingestion_runs_started_at", "ingestion_runs", [sa.text("started_at DESC")])


def downgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    op.drop_index("idx_ingestion_runs_started_at", table_name="ingestion_runs")
    op.create_index("idx_ingestion_runs_started_at", "ingestion_runs", ["started_at"])

    op.drop_index("idx_articles_lang_topic", table_name="articles")
    op.drop_index("idx_articles_published_at", table_name="articles")
    op.create_index("idx_articles_published_at", "articles", ["published_at"])
    op.create_index("idx_articles_lang_topic", "articles", ["lang", "topic", "published_at"])

    op.drop_index("idx_clusters_topic", table_name="event_clusters")
    op.drop_index("idx_clusters_last_updated", table_name="event_clusters")
    op.create_index("idx_clusters_last_updated", "event_clusters", ["last_updated_at"])
    op.create_index("idx_clusters_topic", "event_clusters", ["primary_topic", "last_updated_at"])

    if is_pg:
        op.alter_column("ingestion_runs", "error_details", server_default=None)
        op.alter_column("ingestion_runs", "id", server_default=None)
        op.alter_column("articles", "id", server_default=None)
        op.alter_column("event_clusters", "id", server_default=None)

    op.alter_column("ingestion_runs", "duration_ms", server_default=None)
    for col in (
        "sources_attempted",
        "sources_succeeded",
        "candidates_discovered",
        "candidates_fetched",
        "articles_inserted",
        "duplicates_skipped",
        "extraction_failures",
        "rejected_short_or_invalid",
    ):
        op.alter_column("ingestion_runs", col, server_default=None)
    op.alter_column("ingestion_runs", "status", server_default=None)
    op.alter_column("ingestion_runs", "started_at", server_default=None)

    op.alter_column("articles", "chunk_count", server_default=None)
    op.alter_column("articles", "sentiment_label", server_default=None)
    op.alter_column("articles", "ingested_at", server_default=None)

    for col in (
        "vi_article_count",
        "en_article_count",
        "sentiment_pos_count",
        "sentiment_neu_count",
        "sentiment_neg_count",
    ):
        op.alter_column("event_clusters", col, server_default=None)

    op.alter_column("sources", "consecutive_failures", server_default=None)
    op.alter_column("sources", "is_active", server_default=None)
    op.alter_column("sources", "poll_interval_minutes", server_default=None)
    op.alter_column("sources", "trust_tier", server_default=None)
    op.alter_column("sources", "feed_type", server_default=None)

    op.alter_column(
        "article_entities",
        "confidence",
        existing_type=sa.REAL(),
        type_=sa.Float(),
        existing_nullable=False,
    )
    op.alter_column(
        "articles",
        "sentiment_score",
        existing_type=sa.REAL(),
        type_=sa.Float(),
        existing_nullable=False,
        server_default=None,
    )
    op.alter_column(
        "articles",
        "content_hash",
        existing_type=sa.CHAR(length=64),
        type_=sa.String(length=64),
        existing_nullable=False,
    )
