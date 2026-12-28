from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    CHAR,
    JSON,
    REAL,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    Uuid,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.base import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Source(Base):
    """Configured Vietnamese and international news feeds."""

    __tablename__ = "sources"
    __table_args__ = (
        CheckConstraint("lang IN ('vi', 'en')", name="ck_sources_lang"),
        CheckConstraint(
            "feed_type IN ('rss_trafilatura', 'hackernews_api', 'arxiv_atom')",
            name="ck_sources_feed_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    lang: Mapped[str] = mapped_column(String(5), nullable=False)
    feed_url: Mapped[str] = mapped_column(Text, nullable=False)
    feed_type: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="rss_trafilatura",
        server_default=text("'rss_trafilatura'"),
    )
    default_topic: Mapped[str] = mapped_column(String(32), nullable=False)
    trust_tier: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=1, server_default=text("1")
    )
    poll_interval_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=30, server_default=text("30")
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    last_fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    consecutive_failures: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )

    articles: Mapped[list["Article"]] = relationship(back_populates="source")


class EventCluster(Base):
    """Cross-lingual event cluster grouping VI and EN coverage of the same event."""

    __tablename__ = "event_clusters"
    __table_args__ = (
        Index("idx_clusters_last_updated", text("last_updated_at DESC")),
        Index("idx_clusters_topic", "primary_topic", text("last_updated_at DESC")),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    canonical_title_vi: Mapped[str] = mapped_column(Text, nullable=False)
    summary_vi: Mapped[str | None] = mapped_column(Text, nullable=True)
    primary_topic: Mapped[str] = mapped_column(String(32), nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    vi_article_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    en_article_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    sentiment_pos_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    sentiment_neu_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    sentiment_neg_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    centroid_embedding: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)

    articles: Mapped[list["Article"]] = relationship(back_populates="cluster")


class Article(Base):
    """Ingested and sanitized news article."""

    __tablename__ = "articles"
    __table_args__ = (
        CheckConstraint("lang IN ('vi', 'en')", name="ck_articles_lang"),
        CheckConstraint(
            "sentiment_label IN ('positive', 'neutral', 'negative')",
            name="ck_articles_sentiment_label",
        ),
        Index("idx_articles_published_at", text("published_at DESC")),
        Index("idx_articles_published_id_desc", text("published_at DESC"), text("id DESC")),
        Index("idx_articles_lang_topic", "lang", "topic", text("published_at DESC")),
        Index("idx_articles_cluster_id", "cluster_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    cluster_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("event_clusters.id", ondelete="SET NULL"),
        nullable=True,
    )
    canonical_url: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    content_hash: Mapped[str] = mapped_column(CHAR(64), unique=True, nullable=False)
    lang: Mapped[str] = mapped_column(String(5), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    lead_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    clean_content: Mapped[str] = mapped_column(Text, nullable=False)
    author: Mapped[str | None] = mapped_column(String(128), nullable=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    topic: Mapped[str] = mapped_column(String(32), nullable=False)
    sentiment_label: Mapped[str] = mapped_column(
        String(16), nullable=False, default="neutral", server_default=text("'neutral'")
    )
    sentiment_score: Mapped[float] = mapped_column(
        REAL, nullable=False, default=0.0, server_default=text("0.0")
    )
    chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    event_embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)

    source: Mapped[Source] = relationship(back_populates="articles")
    cluster: Mapped[EventCluster | None] = relationship(back_populates="articles")
    entities: Mapped[list["ArticleEntity"]] = relationship(
        back_populates="article", cascade="all, delete-orphan"
    )


class Entity(Base):
    """Canonicalized named entities extracted across VI and EN articles."""

    __tablename__ = "entities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    canonical_name: Mapped[str] = mapped_column(String(160), nullable=False)
    normalized_key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)

    articles: Mapped[list["ArticleEntity"]] = relationship(
        back_populates="entity", cascade="all, delete-orphan"
    )


class ArticleEntity(Base):
    """Many-to-many link between articles and normalized entities."""

    __tablename__ = "article_entities"
    __table_args__ = (Index("idx_article_entities_entity", "entity_id"),)

    article_id: Mapped[UUID] = mapped_column(
        ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True
    )
    entity_id: Mapped[int] = mapped_column(
        ForeignKey("entities.id", ondelete="CASCADE"), primary_key=True
    )
    mention_text: Mapped[str] = mapped_column(String(160), nullable=False)
    confidence: Mapped[float] = mapped_column(REAL, nullable=False)

    article: Mapped[Article] = relationship(back_populates="entities")
    entity: Mapped[Entity] = relationship(back_populates="articles")


class IngestionRun(Base):
    """Audit log and telemetry for each ingestion batch run."""

    __tablename__ = "ingestion_runs"
    __table_args__ = (Index("idx_ingestion_runs_started_at", text("started_at DESC")),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="running", server_default=text("'running'")
    )
    sources_attempted: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    sources_succeeded: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    candidates_discovered: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    candidates_fetched: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    articles_inserted: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    duplicates_skipped: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    extraction_failures: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    rejected_short_or_invalid: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    duration_ms: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0, server_default=text("0.0")
    )
    error_details: Mapped[dict[str, Any]] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=False,
        default=dict,
    )


class RetentionOutbox(Base):
    """Transactional outbox tracking Qdrant vector deletion for expired articles.

    Intentionally stores NO ForeignKey to ``articles`` (so deleting the article in the same
    transaction preserves the outbox row) and stores NO article text or URLs.
    """

    __tablename__ = "retention_outbox"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'completed')",
            name="ck_retention_outbox_status",
        ),
        Index("idx_retention_outbox_status_updated", "status", "updated_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    article_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="pending", server_default=text("'pending'")
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(300), nullable=True)


class ArticleRetentionDecision(Base):
    __tablename__ = "article_retention_decisions"
    __table_args__ = (
        CheckConstraint("importance_score BETWEEN 0 AND 100", name="ck_importance_score"),
    )
    article_id: Mapped[UUID] = mapped_column(
        ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True
    )
    importance_score: Mapped[int | None] = mapped_column(SmallInteger, index=True)
    retention_tier: Mapped[str] = mapped_column(String(24), index=True)
    score_breakdown: Mapped[dict[str, int]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql")
    )
    decision_reasons: Mapped[list[str]] = mapped_column(JSON().with_variant(JSONB, "postgresql"))
    retain_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    policy_version: Mapped[str] = mapped_column(String(40))
    is_cluster_representative: Mapped[bool] = mapped_column(Boolean)
    last_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sync_status: Mapped[str] = mapped_column(String(16), index=True)
    finalized: Mapped[bool] = mapped_column(Boolean, default=False)


class RetentionLog(Base):
    """Aggregate run history and version-specific safety checkpoints."""

    __tablename__ = "retention_logs"
    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    policy_version: Mapped[str] = mapped_column(String(40))
    kind: Mapped[str] = mapped_column(String(24))
    checkpoint: Mapped[str | None] = mapped_column(String(64), unique=True)
    totals: Mapped[dict[str, Any]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"), default=dict
    )
