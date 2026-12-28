"""Typed Pydantic v2 telemetry models for 7-day rolling news retention & outbox reconciliation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RetentionDryRunReport(BaseModel):
    """Read-only preview of expired records that would be cleaned up by retention."""

    now_utc: str
    cutoff_utc: str
    retention_days: int
    delete_enabled: bool
    qdrant_verified: bool = False
    expired_articles: int = 0
    clusters_to_delete: int = 0
    clusters_to_update: int = 0
    entities_to_prune: int = 0
    pending_outbox_rows: int = 0
    expired_qdrant_points: int = 0


class RetentionRunReport(BaseModel):
    """Execution telemetry emitted by NewsRetentionService.apply."""

    now_utc: str
    cutoff_utc: str
    retention_days: int
    delete_enabled: bool
    noop_reason: str | None = None
    skipped_lock_busy: bool = False
    budget_exhausted: bool = False
    batches_processed: int = 0
    articles_deleted: int = 0
    clusters_deleted: int = 0
    clusters_updated: int = 0
    entities_pruned: int = 0
    outbox_enqueued: int = 0
    outbox_completed: int = 0
    outbox_retried_completed: int = 0
    outbox_remaining_pending: int = 0
    qdrant_reconciled: bool = False
    duration_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)


class RetentionAuditReport(BaseModel):
    """Cross-store consistency audit between PostgreSQL, retention_outbox, and Qdrant."""

    now_utc: str
    cutoff_utc: str
    retention_days: int
    healthy: bool
    orphan_qdrant_points: int = 0
    expired_articles_in_pg: int = 0
    empty_clusters_in_pg: int = 0
    cluster_count_mismatches: int = 0
    orphan_entities_in_pg: int = 0
    pending_outbox_rows: int = 0
    expired_qdrant_points: int = 0
    issues: list[str] = Field(default_factory=list)
