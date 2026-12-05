"""Phase 1 initial schema: sources, event_clusters, articles, entities, ingestion_runs.

Revision ID: 0001_phase1_initial
Revises:
Create Date: 2026-11-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001_phase1_initial"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "sources",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("lang", sa.String(length=5), nullable=False),
        sa.Column("feed_url", sa.Text(), nullable=False),
        sa.Column("feed_type", sa.String(length=32), nullable=False),
        sa.Column("default_topic", sa.String(length=32), nullable=False),
        sa.Column("trust_tier", sa.SmallInteger(), nullable=False),
        sa.Column("poll_interval_minutes", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("last_fetched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consecutive_failures", sa.Integer(), nullable=False),
        sa.CheckConstraint("lang IN ('vi', 'en')", name="ck_sources_lang"),
        sa.CheckConstraint(
            "feed_type IN ('rss_trafilatura', 'hackernews_api', 'arxiv_atom')",
            name="ck_sources_feed_type",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug"),
    )

    op.create_table(
        "event_clusters",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("canonical_title_vi", sa.Text(), nullable=False),
        sa.Column("summary_vi", sa.Text(), nullable=True),
        sa.Column("primary_topic", sa.String(length=32), nullable=False),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("vi_article_count", sa.Integer(), nullable=False),
        sa.Column("en_article_count", sa.Integer(), nullable=False),
        sa.Column("sentiment_pos_count", sa.Integer(), nullable=False),
        sa.Column("sentiment_neu_count", sa.Integer(), nullable=False),
        sa.Column("sentiment_neg_count", sa.Integer(), nullable=False),
        sa.Column("centroid_embedding", sa.LargeBinary(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_clusters_last_updated", "event_clusters", ["last_updated_at"])
    op.create_index("idx_clusters_topic", "event_clusters", ["primary_topic", "last_updated_at"])

    op.create_table(
        "articles",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("cluster_id", sa.Uuid(), nullable=True),
        sa.Column("canonical_url", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("lang", sa.String(length=5), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("lead_excerpt", sa.Text(), nullable=True),
        sa.Column("clean_content", sa.Text(), nullable=False),
        sa.Column("author", sa.String(length=128), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("topic", sa.String(length=32), nullable=False),
        sa.Column("sentiment_label", sa.String(length=16), nullable=False),
        sa.Column("sentiment_score", sa.Float(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.CheckConstraint("lang IN ('vi', 'en')", name="ck_articles_lang"),
        sa.CheckConstraint(
            "sentiment_label IN ('positive', 'neutral', 'negative')",
            name="ck_articles_sentiment_label",
        ),
        sa.ForeignKeyConstraint(["cluster_id"], ["event_clusters.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("canonical_url"),
        sa.UniqueConstraint("content_hash"),
    )
    op.create_index("idx_articles_published_at", "articles", ["published_at"])
    op.create_index("idx_articles_lang_topic", "articles", ["lang", "topic", "published_at"])
    op.create_index("idx_articles_cluster_id", "articles", ["cluster_id"])

    op.create_table(
        "entities",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("canonical_name", sa.String(length=160), nullable=False),
        sa.Column("normalized_key", sa.String(length=160), nullable=False),
        sa.Column("entity_type", sa.String(length=32), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("normalized_key"),
    )

    op.create_table(
        "article_entities",
        sa.Column("article_id", sa.Uuid(), nullable=False),
        sa.Column("entity_id", sa.Integer(), nullable=False),
        sa.Column("mention_text", sa.String(length=160), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["article_id"], ["articles.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["entity_id"], ["entities.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("article_id", "entity_id"),
    )
    op.create_index("idx_article_entities_entity", "article_entities", ["entity_id"])

    op.create_table(
        "ingestion_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("sources_attempted", sa.Integer(), nullable=False),
        sa.Column("sources_succeeded", sa.Integer(), nullable=False),
        sa.Column("candidates_discovered", sa.Integer(), nullable=False),
        sa.Column("candidates_fetched", sa.Integer(), nullable=False),
        sa.Column("articles_inserted", sa.Integer(), nullable=False),
        sa.Column("duplicates_skipped", sa.Integer(), nullable=False),
        sa.Column("extraction_failures", sa.Integer(), nullable=False),
        sa.Column("rejected_short_or_invalid", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column(
            "error_details",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_ingestion_runs_started_at", "ingestion_runs", ["started_at"])


def downgrade() -> None:
    op.drop_index("idx_ingestion_runs_started_at", table_name="ingestion_runs")
    op.drop_table("ingestion_runs")
    op.drop_index("idx_article_entities_entity", table_name="article_entities")
    op.drop_table("article_entities")
    op.drop_table("entities")
    op.drop_index("idx_articles_cluster_id", table_name="articles")
    op.drop_index("idx_articles_lang_topic", table_name="articles")
    op.drop_index("idx_articles_published_at", table_name="articles")
    op.drop_table("articles")
    op.drop_index("idx_clusters_topic", table_name="event_clusters")
    op.drop_index("idx_clusters_last_updated", table_name="event_clusters")
    op.drop_table("event_clusters")
    op.drop_table("sources")
