"""Shared UTC retention clock, 7-day cutoff logic, and cache TTL budget constants."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta

from src.core.config import Settings, get_settings

# Coordinated multi-layer read cache budget:
# Backend BoundedTTLCache (10s) + Next.js ISR revalidate (15s) = 25s <= 30s max staleness.
READ_CACHE_TTL_SEC: float = 10.0
READ_CACHE_CONTROL_HEADER: str = "public, max-age=10, stale-while-revalidate=5"

_CLOCK_OVERRIDE_UTC: ContextVar[datetime | None] = ContextVar(
    "omninews_clock_override_utc",
    default=None,
)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize any naive or offset-aware datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def get_utc_now() -> datetime:
    """Return current UTC datetime (or fixed override inside deterministic tests)."""
    fixed = _CLOCK_OVERRIDE_UTC.get()
    if fixed is not None:
        return ensure_utc(fixed)
    return datetime.now(UTC)


@contextmanager
def override_utc_now(fixed_utc: datetime) -> Iterator[datetime]:
    """Deterministically pin the shared retention clock inside tests."""
    normalized = ensure_utc(fixed_utc)
    token = _CLOCK_OVERRIDE_UTC.set(normalized)
    try:
        yield normalized
    finally:
        _CLOCK_OVERRIDE_UTC.reset(token)


def effective_retention_days(settings: Settings | None = None) -> int:
    """Return configured retention window in days (default 7)."""
    cfg = settings or get_settings()
    return max(1, int(cfg.news_retention_days))


def compute_retention_cutoff(
    now_utc: datetime | None = None,
    *,
    retention_days: int | None = None,
    settings: Settings | None = None,
) -> datetime:
    """Compute canonical UTC cutoff = now_utc - retention_days.

    Articles with ``published_at >= cutoff`` are retained; ``published_at < cutoff`` are expired.
    """
    ref = ensure_utc(now_utc) if now_utc is not None else get_utc_now()
    days = (
        max(1, int(retention_days))
        if retention_days is not None
        else effective_retention_days(settings)
    )
    return ref - timedelta(days=days)


def is_within_retention(
    published_at: datetime,
    *,
    cutoff: datetime | None = None,
    now_utc: datetime | None = None,
    retention_days: int | None = None,
    settings: Settings | None = None,
) -> bool:
    """Return True iff ``published_at`` (UTC) is on or after the retention cutoff."""
    eff_cutoff = (
        ensure_utc(cutoff)
        if cutoff is not None
        else compute_retention_cutoff(
            now_utc,
            retention_days=retention_days,
            settings=settings,
        )
    )
    return ensure_utc(published_at) >= eff_cutoff


def parse_iso_utc_or_none(raw_iso: str | None) -> datetime | None:
    """Parse an ISO8601 UTC timestamp string safely, returning None on failure."""
    if not raw_iso or not raw_iso.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw_iso.strip().replace("Z", "+00:00"))
        return ensure_utc(dt)
    except ValueError:
        return None
