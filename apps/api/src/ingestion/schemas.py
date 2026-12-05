from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RawFeedCandidate(BaseModel):
    """Candidate article discovered from an RSS, Atom, or API feed."""

    source_id: int
    source_slug: str
    source_lang: Literal["vi", "en"]
    default_topic: str
    raw_url: str
    canonical_url: str
    title_hint: str | None = None
    summary_hint: str | None = None
    author_hint: str | None = None
    published_at_hint: datetime | None = None
    prebuilt_content: str | None = None


class CleanedArticlePayload(BaseModel):
    """Sanitized and deduplicated article ready for database persistence."""

    source_id: int
    canonical_url: str
    content_hash: str = Field(min_length=64, max_length=64)
    lang: Literal["vi", "en"]
    title: str = Field(min_length=3)
    lead_excerpt: str | None = None
    clean_content: str = Field(min_length=50)
    author: str | None = None
    published_at: datetime
    topic: str
    simhash: int | None = None
    title_fingerprint: str = ""


class IngestionBatchReport(BaseModel):
    """Structured telemetry summary for an ingestion run."""

    run_id: str
    status: Literal["completed", "completed_with_errors", "failed"]
    sources_attempted: int = 0
    sources_succeeded: int = 0
    candidates_discovered: int = 0
    candidates_fetched: int = 0
    articles_inserted: int = 0
    articles_enriched: int = 0
    entities_linked: int = 0
    chunks_indexed: int = 0
    clusters_created: int = 0
    clusters_merged: int = 0
    duplicates_skipped: int = 0
    extraction_failures: int = 0
    rejected_short_or_invalid: int = 0
    vi_fetched: int = 0
    en_fetched: int = 0
    vi_succeeded: int = 0
    en_succeeded: int = 0
    parse_success_rate: float = 0.0
    duration_seconds: float = 0.0
    source_errors: dict[str, str] = Field(default_factory=dict)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    batch_urls: list[str] = Field(default_factory=list)
