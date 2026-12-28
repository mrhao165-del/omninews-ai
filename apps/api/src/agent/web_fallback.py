import asyncio
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from urllib.parse import urljoin, urlparse
from uuid import NAMESPACE_URL, uuid5

import httpx
import structlog
import trafilatura
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from src.core.config import Settings, get_settings
from src.core.network_security import (
    is_safe_public_http_url as is_safe_public_http_url,
)
from src.core.network_security import (
    is_safe_resolved_public_url as is_safe_resolved_public_url,
)
from src.core.retention import compute_retention_cutoff, ensure_utc, get_utc_now
from src.ingestion.extractors import parse_timestamp_utc
from src.ingestion.sanitizer import (
    _VI_SPECIFIC_CHARS,
    contains_forbidden_artifacts,
    detect_article_lang,
    is_paywall_or_survey_stub,
    sanitize_untrusted_text,
)
from src.nlp.schemas import RerankItem
from src.nlp.service import get_nlp_service
from src.retrieval.schemas import LangCode, RetrievedSource

logger = structlog.get_logger(__name__)
_TAVILY_SEARCH_URL = "https://api.tavily.com/search"
_MAX_WEB_HTML_BYTES = 512 * 1024
_ALLOWED_TEXT_MIMES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/xml",
    "text/xml",
)


class WebRerankNLPProtocol(Protocol):
    """Minimal reranker interface required by WebFallbackService."""

    async def rerank_async(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
        max_length: int | None = None,
    ) -> list[RerankItem]: ...


_URL_YMD_RE = re.compile(r"/(20\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])(?:/|\b)")


@dataclass(frozen=True)
class _RawWebHit:
    url: str
    title: str
    snippet: str
    domain: str
    published_at: datetime | None = None


def _extract_url_date(url: str) -> datetime | None:
    m = _URL_YMD_RE.search(url)
    if not m:
        return None
    try:
        return parse_timestamp_utc(f"{m.group(1)}-{m.group(2)}-{m.group(3)}T00:00:00Z")
    except ValueError:
        return None


def _normalize_web_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    clean = parsed._replace(fragment="")
    return clean.geturl().rstrip("/")


def _ddgs_search_sync(query: str, max_results: int) -> list[_RawWebHit]:
    hits: list[_RawWebHit] = []
    has_vi = any(ch in _VI_SPECIFIC_CHARS for ch in query)
    region = "vn-vi" if has_vi else "us-en"
    try:
        with DDGS() as ddgs:
            rows = ddgs.text(
                query,
                region=region,
                safesearch="moderate",
                timelimit="w",
                max_results=max_results,
            )
    except DDGSException as exc:
        if "no results found" in str(exc).lower():
            return []
        raise
    for row in rows:
        href = str(row.get("href") or row.get("url") or "").strip()
        if not href or not is_safe_public_http_url(href):
            continue
        title = str(row.get("title") or "").strip()
        snippet = str(row.get("body") or row.get("snippet") or "").strip()
        host = (urlparse(href).hostname or "web").removeprefix("www.")
        hits.append(_RawWebHit(url=href, title=title, snippet=snippet, domain=host))
    return hits


def _trafilatura_extract_sync(html: str) -> tuple[str, datetime | None]:
    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        no_fallback=False,
    )
    meta = trafilatura.extract_metadata(html)
    meta_date = parse_timestamp_utc(getattr(meta, "date", None) if meta else None)
    return (extracted or ""), meta_date


class WebFallbackService:
    """Async Tavily -> DuckDuckGo + Trafilatura + Sanitizer fallback capped to safe public URLs."""

    def __init__(
        self,
        settings: Settings | None = None,
        nlp_service: WebRerankNLPProtocol | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._nlp_service = nlp_service
        self._external_http = http_client

    def _resolve_nlp(self) -> WebRerankNLPProtocol:
        if self._nlp_service is not None:
            return self._nlp_service
        return get_nlp_service()

    async def _search_tavily(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[_RawWebHit]:
        api_key = self.settings.tavily_api_key.strip()
        if not api_key:
            return []
        resp = await client.post(
            _TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "topic": "news",
                "days": min(7, self.settings.news_retention_days),
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=self.settings.agent_web_fallback_timeout_sec,
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])
        hits: list[_RawWebHit] = []
        for row in results:
            href = str(row.get("url") or "").strip()
            if not href or not is_safe_public_http_url(href):
                continue
            title = str(row.get("title") or "").strip()
            snippet = str(row.get("content") or "").strip()
            host = (urlparse(href).hostname or "web").removeprefix("www.")
            pub_dt = parse_timestamp_utc(row.get("published_date"))
            hits.append(
                _RawWebHit(
                    url=href,
                    title=title,
                    snippet=snippet,
                    domain=host,
                    published_at=pub_dt,
                )
            )
        return hits

    async def _search_single_query(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[_RawWebHit]:
        if not query.strip():
            return []

        if self.settings.tavily_api_key.strip():
            try:
                tavily_hits = await self._search_tavily(client, query, max_results)
                if tavily_hits:
                    return tavily_hits
            except Exception as exc:
                logger.warning(
                    "web_fallback_tavily_failed_switching_ddg",
                    error=f"{type(exc).__name__}: {exc}",
                )

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_ddgs_search_sync, query, max_results),
                timeout=self.settings.agent_web_fallback_timeout_sec,
            )
        except Exception as exc:
            logger.warning(
                "web_fallback_ddg_failed",
                query=query[:80],
                error=f"{type(exc).__name__}: {exc}",
            )
            return []

    async def _fetch_and_sanitize_hit(
        self,
        client: httpx.AsyncClient,
        hit: _RawWebHit,
        *,
        cutoff_dt: datetime | None = None,
    ) -> tuple[_RawWebHit, str, str, LangCode, datetime | None] | None:
        allow_nxdomain = self._external_http is not None
        if not await is_safe_resolved_public_url(hit.url, allow_nxdomain=allow_nxdomain):
            return None
        eff_cutoff = (
            ensure_utc(cutoff_dt)
            if cutoff_dt is not None
            else compute_retention_cutoff(
                get_utc_now(), retention_days=min(7, self.settings.news_retention_days)
            )
        )
        raw_body = ""
        extracted_date: datetime | None = hit.published_at or _extract_url_date(hit.url)
        if extracted_date is not None and ensure_utc(extracted_date) < eff_cutoff:
            return None
        current_url = hit.url
        try:
            for _ in range(3):
                if not await is_safe_resolved_public_url(
                    current_url, allow_nxdomain=allow_nxdomain
                ):
                    return None
                async with client.stream(
                    "GET",
                    current_url,
                    follow_redirects=False,
                    timeout=3.5,
                    headers={"User-Agent": "OmniNewsAI/1.0 (+https://omninews.local)"},
                ) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location", "").strip()
                        if not loc:
                            break
                        current_url = urljoin(current_url, loc)
                        if not await is_safe_resolved_public_url(
                            current_url, allow_nxdomain=allow_nxdomain
                        ):
                            return None
                        continue

                    if resp.status_code == 200:
                        ctype = (
                            resp.headers.get("content-type", "").lower().split(";", 1)[0].strip()
                        )
                        if ctype and not any(ctype.startswith(m) for m in _ALLOWED_TEXT_MIMES):
                            break
                        buf = bytearray()
                        async for chunk in resp.aiter_bytes(chunk_size=16384):
                            remaining = _MAX_WEB_HTML_BYTES - len(buf)
                            if remaining <= 0:
                                break
                            buf.extend(chunk[:remaining])
                            if len(buf) >= _MAX_WEB_HTML_BYTES:
                                break
                        if buf:
                            enc = resp.encoding or "utf-8"
                            html_text = bytes(buf).decode(enc, errors="replace")
                            raw_body, meta_date = await asyncio.to_thread(
                                _trafilatura_extract_sync, html_text
                            )
                            if meta_date is not None:
                                extracted_date = extracted_date or meta_date
                    break
        except Exception:  # noqa: S110
            raw_body = ""

        if extracted_date is not None and ensure_utc(extracted_date) < eff_cutoff:
            return None

        clean_title = sanitize_untrusted_text(hit.title)
        chosen_raw = raw_body if len(raw_body.strip()) >= 120 else hit.snippet
        clean_excerpt = sanitize_untrusted_text(chosen_raw)[:900].strip()

        if len(clean_excerpt) < 40:
            clean_excerpt = sanitize_untrusted_text(hit.snippet)[:900].strip()
        if not clean_title or len(clean_excerpt) < 25:
            return None
        if contains_forbidden_artifacts(clean_title) or contains_forbidden_artifacts(clean_excerpt):
            return None
        if is_paywall_or_survey_stub(clean_excerpt):
            clean_excerpt = sanitize_untrusted_text(hit.snippet)[:900].strip()
            if len(clean_excerpt) < 25 or is_paywall_or_survey_stub(clean_excerpt):
                return None

        lang = detect_article_lang(f"{clean_title}\n{clean_excerpt}", "en")
        safe_hit = _RawWebHit(
            url=current_url if is_safe_public_http_url(current_url) else hit.url,
            title=clean_title,
            snippet=hit.snippet,
            domain=hit.domain,
            published_at=extracted_date,
        )
        return safe_hit, clean_title, clean_excerpt, lang, extracted_date

    async def search_and_rerank(
        self,
        *,
        user_question: str,
        query_vi: str,
        query_en: str,
        max_results: int | None = None,
        reference_time: datetime | None = None,
    ) -> list[RetrievedSource]:
        """Search live Web sources bilingually, enforce 7d freshness, sanitize, and rerank."""
        eff_max = max_results or self.settings.agent_web_fallback_max_results
        ref_utc = ensure_utc(reference_time) if reference_time is not None else get_utc_now()
        cutoff_dt = compute_retention_cutoff(
            ref_utc, retention_days=min(7, self.settings.news_retention_days)
        )

        queries: list[str] = []
        for q in (query_en.strip(), query_vi.strip()):
            if q and q.lower() not in {x.lower() for x in queries}:
                queries.append(q)
        if not queries and user_question.strip():
            queries.append(user_question.strip())
        if not queries:
            return []

        own_http = False
        if self._external_http is not None:
            client = self._external_http
        else:
            client = httpx.AsyncClient()
            own_http = True

        try:
            search_batches = await asyncio.gather(
                *(self._search_single_query(client, q, eff_max) for q in queries)
            )
            deduped_hits: list[_RawWebHit] = []
            seen_urls: set[str] = set()
            for batch in search_batches:
                for hit in batch:
                    norm = _normalize_web_url(hit.url)
                    if norm not in seen_urls:
                        seen_urls.add(norm)
                        deduped_hits.append(hit)
                if len(deduped_hits) >= eff_max * 2:
                    break

            target_hits = deduped_hits[: eff_max * 2]
            if not target_hits:
                return []

            cleaned_outcomes = await asyncio.gather(
                *(self._fetch_and_sanitize_hit(client, h, cutoff_dt=cutoff_dt) for h in target_hits)
            )
            valid_items = [item for item in cleaned_outcomes if item is not None]
            if not valid_items:
                return []

            passages = [
                f"{title}\n{excerpt}"[: self.settings.retrieval_rerank_max_chars]
                for _, title, excerpt, _, _ in valid_items
            ]
            nlp = self._resolve_nlp()
            ranked = await nlp.rerank_async(
                user_question or queries[0],
                passages,
                top_k=min(eff_max, len(valid_items)),
                batch_size=4,
                max_length=self.settings.retrieval_rerank_max_tokens,
            )
            now_iso = ref_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

            sources: list[RetrievedSource] = []
            for r_item in ranked:
                if not (0 <= r_item.index < len(valid_items)):
                    continue
                if r_item.score < self.settings.retrieval_min_rerank_score:
                    continue
                hit, title, excerpt, lang, pub_dt = valid_items[r_item.index]
                pub_iso = ensure_utc(pub_dt).strftime("%Y-%m-%dT%H:%M:%SZ") if pub_dt else now_iso
                sources.append(
                    RetrievedSource(
                        citation_id=len(sources) + 1,
                        article_id=str(uuid5(NAMESPACE_URL, f"web:{hit.url}")),
                        cluster_id=None,
                        chunk_index=0,
                        lang=lang,
                        source_slug=f"web-{hit.domain[:48]}",
                        source_name=f"Web ({hit.domain})",
                        title=title,
                        url=hit.url,
                        published_at=pub_iso,
                        topic="world",
                        sentiment_label="neutral",
                        rerank_score=round(float(r_item.score), 6),
                        rrf_score=0.0,
                        excerpt=excerpt,
                        origin="web_fallback",
                    )
                )
            return sources
        finally:
            if own_http:
                await client.aclose()
