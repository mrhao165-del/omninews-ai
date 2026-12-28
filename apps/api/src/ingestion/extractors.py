import asyncio
import email.utils
import re
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import urlparse

import feedparser
import httpx
import trafilatura

from src.core.config import Settings, get_settings
from src.core.network_security import is_safe_public_http_url, safe_fetch_html_document
from src.core.retention import compute_retention_cutoff, ensure_utc, get_utc_now
from src.db.models import Source
from src.ingestion.quality_gate import QualityGateConfig, evaluate_article_quality
from src.ingestion.sanitizer import (
    compute_content_hash,
    extract_trailing_vietnamese_author,
    sanitize_untrusted_text,
)
from src.ingestion.schemas import CleanedArticlePayload, RawFeedCandidate
from src.ingestion.url_utils import (
    canonicalize_url,
    infer_topic_from_url,
    is_blocked_redirect_target,
    is_non_article_media_url,
)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 OmniNewsBot/1.0"
)
DEFAULT_HEADERS = {
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}


def parse_timestamp_utc(raw_value: Any) -> datetime | None:
    """Parse RSS/ISO/struct_time timestamp into a timezone-aware UTC datetime."""
    if raw_value is None:
        return None
    if isinstance(raw_value, datetime):
        return raw_value.astimezone(UTC) if raw_value.tzinfo else raw_value.replace(tzinfo=UTC)
    if isinstance(raw_value, (int, float)):
        return datetime.fromtimestamp(float(raw_value), tz=UTC)
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return None
        try:
            dt = email.utils.parsedate_to_datetime(text)
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        except (TypeError, ValueError):
            pass
        try:
            iso = text.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso)
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def _parse_feed_sync(raw_bytes: bytes) -> feedparser.FeedParserDict:
    return feedparser.parse(raw_bytes)


_HTML_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r'<meta[^>]+(?:property|name)=["\'](?:article:published_time|og:published_time|pubdate|publish-date|date)["\'][^>]+content=["\']([^"\']+)["\']',
        flags=re.IGNORECASE,
    ),
    re.compile(
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:article:published_time|og:published_time|pubdate|publish-date|date)["\']',
        flags=re.IGNORECASE,
    ),
    re.compile(r'"datePublished"\s*:\s*"([^"]+)"', flags=re.IGNORECASE),
    re.compile(r'<time[^>]+datetime=["\']([^"\']+)["\']', flags=re.IGNORECASE),
)


def _extract_html_fallback_date(html_text: str) -> datetime | None:
    """Fallback HTML parser for article published timestamps when RSS & Trafilatura omit them."""
    head_slice = html_text[:60_000]
    for pat in _HTML_DATE_PATTERNS:
        m = pat.search(head_slice)
        if m:
            dt = parse_timestamp_utc(m.group(1))
            if dt is not None:
                return dt
    return None


def _extract_trafilatura_sync(
    html_text: str,
    url: str,
    min_chars: int,
) -> tuple[str | None, str | None, str | None, datetime | None]:
    extracted = trafilatura.extract(
        html_text,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=True,
        deduplicate=True,
    )
    if not extracted or len(extracted.strip()) < min_chars:
        extracted = trafilatura.extract(
            html_text,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        )

    metadata = trafilatura.extract_metadata(html_text, default_url=url)
    meta_title = getattr(metadata, "title", None) if metadata else None
    meta_author = getattr(metadata, "author", None) if metadata else None
    meta_date = parse_timestamp_utc(getattr(metadata, "date", None) if metadata else None)
    if meta_date is None:
        meta_date = _extract_html_fallback_date(html_text)
    return extracted, meta_title, meta_author, meta_date


async def discover_source_candidates(
    source: Source,
    client: httpx.AsyncClient,
    max_items: int = 30,
) -> list[RawFeedCandidate]:
    """Fetch and parse candidates from RSS/Atom or Hacker News API asynchronously."""
    source_lang: Literal["vi", "en"] = "vi" if source.lang == "vi" else "en"

    if source.feed_type == "hackernews_api":
        return await _discover_hackernews_candidates(source, source_lang, client, max_items)

    if not is_safe_public_http_url(source.feed_url):
        raise ValueError(f"Unsafe feed URL blocked: {source.feed_url}")

    response = await client.get(source.feed_url, follow_redirects=True)
    response.raise_for_status()
    parsed = await asyncio.to_thread(_parse_feed_sync, response.content)

    candidates: list[RawFeedCandidate] = []
    seen_urls: set[str] = set()
    for entry in getattr(parsed, "entries", []):
        raw_link = str(entry.get("link") or entry.get("id") or "").strip()
        if not raw_link:
            continue
        canonical_url = canonicalize_url(raw_link)
        parsed_path = urlparse(canonical_url).path
        if (
            not is_safe_public_http_url(canonical_url)
            or canonical_url in seen_urls
            or is_non_article_media_url(canonical_url)
            or parsed_path in {"", "/"}
        ):
            continue
        seen_urls.add(canonical_url)

        title_hint = sanitize_untrusted_text(str(entry.get("title") or "")) or None
        summary_hint = sanitize_untrusted_text(str(entry.get("summary") or "")) or None
        author_hint = sanitize_untrusted_text(str(entry.get("author") or "")) or None
        published_hint = parse_timestamp_utc(entry.get("published")) or parse_timestamp_utc(
            entry.get("updated")
        )

        prebuilt_content: str | None = None
        if source.feed_type == "arxiv_atom" and title_hint and summary_hint:
            prebuilt_content = f"{title_hint}\n\n{summary_hint}"

        candidates.append(
            RawFeedCandidate(
                source_id=source.id,
                source_slug=source.slug,
                source_lang=source_lang,
                default_topic=source.default_topic,
                raw_url=raw_link,
                canonical_url=canonical_url,
                title_hint=title_hint,
                summary_hint=summary_hint,
                author_hint=author_hint[:128] if author_hint else None,
                published_at_hint=published_hint,
                prebuilt_content=prebuilt_content,
            )
        )
        if len(candidates) >= max_items:
            break

    return candidates


async def _discover_hackernews_candidates(
    source: Source,
    source_lang: Literal["vi", "en"],
    client: httpx.AsyncClient,
    max_items: int,
) -> list[RawFeedCandidate]:
    resp = await client.get(source.feed_url, follow_redirects=True)
    resp.raise_for_status()
    story_ids = list(resp.json())[: max_items * 2]

    sem = asyncio.Semaphore(6)

    async def fetch_item(item_id: int) -> dict[str, Any] | None:
        async with sem:
            item_resp = await client.get(
                f"https://hacker-news.firebaseio.com/v0/item/{item_id}.json"
            )
            if item_resp.status_code != 200:
                return None
            data: Any = item_resp.json()
            return data if isinstance(data, dict) else None

    items = await asyncio.gather(*(fetch_item(sid) for sid in story_ids), return_exceptions=True)

    candidates: list[RawFeedCandidate] = []
    seen_urls: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "story" or int(item.get("score") or 0) < 100:
            continue
        raw_link = str(item.get("url") or "").strip()
        if not raw_link:
            continue
        canonical_url = canonicalize_url(raw_link)
        parsed_path = urlparse(canonical_url).path
        if (
            not is_safe_public_http_url(canonical_url)
            or canonical_url in seen_urls
            or is_non_article_media_url(canonical_url)
            or parsed_path in {"", "/"}
        ):
            continue
        seen_urls.add(canonical_url)

        title_hint = sanitize_untrusted_text(str(item.get("title") or "")) or None
        author_hint = sanitize_untrusted_text(str(item.get("by") or "")) or None
        published_hint = parse_timestamp_utc(item.get("time"))

        candidates.append(
            RawFeedCandidate(
                source_id=source.id,
                source_slug=source.slug,
                source_lang=source_lang,
                default_topic=source.default_topic,
                raw_url=raw_link,
                canonical_url=canonical_url,
                title_hint=title_hint,
                author_hint=author_hint[:128] if author_hint else None,
                published_at_hint=published_hint,
            )
        )
        if len(candidates) >= max_items:
            break

    return candidates


async def fetch_and_clean_candidate(
    candidate: RawFeedCandidate,
    client: httpx.AsyncClient,
    min_content_chars: int,
    *,
    settings: Settings | None = None,
    ignore_age_limit: bool = False,
    strict: bool = False,
) -> tuple[CleanedArticlePayload | None, str]:
    """Fetch full HTML safely, extract clean text, and validate via 8-layer Quality Gate.

    Returns (payload, status) where status is 'ok' or a deterministic RejectionReason string.
    """
    eff_settings = settings or get_settings()
    ref_now = get_utc_now()

    # Reject feed candidates that are already expired before fetching HTML or running ONNX.
    if (
        not ignore_age_limit
        and eff_settings.should_enforce_freshness
        and candidate.published_at_hint is not None
    ):
        retention_days = min(
            eff_settings.ingest_max_article_age_days,
            eff_settings.news_retention_days,
        )
        cutoff_dt = compute_retention_cutoff(ref_now, retention_days=retention_days)
        if ensure_utc(candidate.published_at_hint) < cutoff_dt:
            return None, "invalid_or_stale_date"

    raw_content: str | None = candidate.prebuilt_content
    meta_title: str | None = None
    meta_author: str | None = None
    meta_date: datetime | None = None
    resolved_url = candidate.canonical_url

    if raw_content is None:
        transport = getattr(client, "_transport", None)
        allow_nxdomain = eff_settings.app_env == "test" or not isinstance(
            transport, httpx.AsyncHTTPTransport
        )
        fetch_res = await safe_fetch_html_document(
            client,
            candidate.canonical_url,
            max_bytes=eff_settings.ingest_max_response_bytes,
            allow_nxdomain=allow_nxdomain,
            blocked_url_predicate=is_blocked_redirect_target,
        )
        if not fetch_res.ok or not fetch_res.html_text:
            return None, fetch_res.failure_reason or "http_error"

        resolved_url = canonicalize_url(fetch_res.final_url) or candidate.canonical_url
        raw_content, meta_title, meta_author, meta_date = await asyncio.to_thread(
            _extract_trafilatura_sync,
            fetch_res.html_text,
            resolved_url,
            min_content_chars,
        )

    if not raw_content:
        return None, "extraction_empty"

    clean_content = sanitize_untrusted_text(raw_content)
    title = sanitize_untrusted_text(candidate.title_hint or meta_title or "")

    gate_config = QualityGateConfig.from_settings(
        eff_settings,
        min_content_chars_override=min_content_chars,
        is_prebuilt_abstract=candidate.prebuilt_content is not None,
        ignore_age_limit=ignore_age_limit,
        strict=strict,
    )
    verdict = await asyncio.to_thread(
        evaluate_article_quality,
        title=title,
        clean_content=clean_content,
        published_at=candidate.published_at_hint or meta_date,
        summary_hint=candidate.summary_hint,
        fallback_lang=candidate.source_lang,
        config=gate_config,
        reference_now=ref_now,
    )
    if not verdict.passed or verdict.detected_lang is None:
        return None, verdict.reason or "low_prose_quality"

    author = sanitize_untrusted_text(candidate.author_hint or meta_author or "") or None
    if author is None and candidate.source_lang == "vi":
        author = extract_trailing_vietnamese_author(clean_content)
    if author:
        author = author[:128]

    content_hash = compute_content_hash(clean_content)
    resolved_topic = infer_topic_from_url(resolved_url, candidate.default_topic)

    payload = CleanedArticlePayload(
        source_id=candidate.source_id,
        canonical_url=resolved_url,
        content_hash=content_hash,
        lang=verdict.detected_lang,
        title=title,
        lead_excerpt=verdict.clean_lead or None,
        clean_content=clean_content,
        author=author,
        published_at=verdict.normalized_published_at or ref_now,
        topic=resolved_topic,
        simhash=verdict.simhash,
        title_fingerprint=verdict.title_fingerprint,
    )
    return payload, "ok"
