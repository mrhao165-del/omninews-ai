import asyncio
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import httpx
import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sqlalchemy import delete, exists, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings, get_settings
from src.db.models import Article, ArticleEntity, Entity, IngestionRun, Source
from src.ingestion.extractors import (
    DEFAULT_HEADERS,
    discover_source_candidates,
    fetch_and_clean_candidate,
)
from src.ingestion.quality_gate import (
    compute_text_simhash,
    hamming_distance_64,
    normalized_title_fingerprint,
)
from src.ingestion.schemas import CleanedArticlePayload, IngestionBatchReport, RawFeedCandidate
from src.nlp.clustering import EventClusteringService
from src.nlp.enrichment import ArticleEnrichmentProcessor
from src.nlp.service import NLPInferenceProtocol

logger = structlog.get_logger(__name__)
_EXTRACTION_FAILURE_STATUSES: frozenset[str] = frozenset(
    {
        "http_error",
        "invalid_content_type",
        "response_too_large",
        "unsafe_or_media_redirect",
        "extraction_empty",
        "extraction_failed",
    }
)


def _interleave_by_source(
    candidates: list[RawFeedCandidate], limit: int | None
) -> list[RawFeedCandidate]:
    """Round-robin interleave candidates across sources so sampling is balanced."""
    buckets: dict[str, list[RawFeedCandidate]] = defaultdict(list)
    for cand in candidates:
        buckets[cand.source_slug].append(cand)

    ordered: list[RawFeedCandidate] = []
    keys = list(buckets.keys())
    idx = 0
    while True:
        added = False
        for key in keys:
            bucket = buckets[key]
            if idx < len(bucket):
                ordered.append(bucket[idx])
                added = True
                if limit is not None and len(ordered) >= limit:
                    return ordered
        if not added:
            break
        idx += 1
    return ordered


def _select_balanced_candidates(
    candidates: list[RawFeedCandidate], limit: int
) -> list[RawFeedCandidate]:
    """Select up to `limit` candidates while alternating VI/EN and sources evenly."""
    vi = _interleave_by_source([c for c in candidates if c.source_lang == "vi"], None)
    en = _interleave_by_source([c for c in candidates if c.source_lang != "vi"], None)
    balanced: list[RawFeedCandidate] = []
    max_len = max(len(vi), len(en), 0)
    for idx in range(max_len):
        if idx < len(vi):
            balanced.append(vi[idx])
            if len(balanced) >= limit:
                break
        if idx < len(en):
            balanced.append(en[idx])
            if len(balanced) >= limit:
                break
    return balanced


class AsyncIngestionPipeline:
    """Fault-tolerant, idempotent cross-lingual RSS + Web article ingestion pipeline."""

    COOLDOWN_SECONDS: int = 3600
    MAX_CONSECUTIVE_FAILURES: int = 3

    def __init__(
        self,
        settings: Settings | None = None,
        nlp_service: NLPInferenceProtocol | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._nlp_service = nlp_service
        self._qdrant_client = qdrant_client

    async def run(
        self,
        session: AsyncSession,
        *,
        run_id: UUID | None = None,
        max_per_source: int = 25,
        max_new_articles: int | None = None,
        target_vi: int | None = None,
        target_en: int | None = None,
        allowed_urls: set[str] | None = None,
        respect_schedule: bool = False,
        force: bool = False,
        ignore_age_limit: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionBatchReport:
        """Discover, pre-deduplicate, fetch, sanitize, and persist articles."""
        inserted_ids: list[UUID] = []
        eff_run_id = run_id or uuid4()
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()

        all_active_sources = list(
            (
                await session.scalars(
                    select(Source).where(Source.is_active.is_(True)).order_by(Source.id)
                )
            ).all()
        )

        report = IngestionBatchReport(
            run_id=str(eff_run_id),
            status="completed",
        )

        sources: list[Source] = []
        for src in all_active_sources:
            last_dt = src.last_fetched_at
            if last_dt is not None and last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=UTC)

            if (
                not force
                and src.consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES
                and last_dt is not None
                and (started_at - last_dt).total_seconds() < self.COOLDOWN_SECONDS
            ):
                report.source_errors[src.slug] = (
                    f"CircuitBreakerOpen: skipped ({src.consecutive_failures} consecutive failures)"
                )
                continue

            if (
                respect_schedule
                and not force
                and last_dt is not None
                and (started_at - last_dt).total_seconds() < src.poll_interval_minutes * 60
            ):
                continue

            sources.append(src)

        report.sources_attempted = len(sources)

        own_client = http_client is None
        client = http_client or httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            timeout=httpx.Timeout(self.settings.ingest_http_timeout_sec),
        )

        try:
            discovered = await self._discover_all(sources, client, max_per_source, report)
            report.candidates_discovered = len(discovered)

            unique_discovered: list[RawFeedCandidate] = []
            seen_batch_urls: set[str] = set()
            for cand in discovered:
                if cand.canonical_url in seen_batch_urls:
                    report.duplicates_skipped += 1
                    continue
                seen_batch_urls.add(cand.canonical_url)
                unique_discovered.append(cand)

            if allowed_urls is not None:
                unique_discovered = [
                    c for c in unique_discovered if c.canonical_url in allowed_urls
                ]

            if target_vi is not None or target_en is not None:
                vi_pool = [c for c in unique_discovered if c.source_lang == "vi"]
                en_pool = [c for c in unique_discovered if c.source_lang == "en"]
                batch_pool = _interleave_by_source(vi_pool, target_vi) + _interleave_by_source(
                    en_pool, target_en
                )
            else:
                batch_pool = unique_discovered
            report.batch_urls = [c.canonical_url for c in batch_pool]

            # Pre-deduplicate URLs already in DB before making article HTTP requests
            existing_urls = await self._fetch_existing_urls(
                session, [c.canonical_url for c in batch_pool]
            )
            selected: list[RawFeedCandidate] = []
            for cand in batch_pool:
                if cand.canonical_url in existing_urls:
                    report.duplicates_skipped += 1
                    continue
                selected.append(cand)
            if max_new_articles is not None and len(selected) > max_new_articles:
                selected = _select_balanced_candidates(selected, max_new_articles)
            report.candidates_fetched = len(selected)

            cleaned_payloads = await self._fetch_and_extract_all(
                selected,
                client,
                report,
                ignore_age_limit=ignore_age_limit,
            )
            filtered_payloads = await self._filter_near_duplicates(
                session, cleaned_payloads, report
            )
            inserted_ids = await self._persist_articles(session, filtered_payloads, report)
            report.articles_inserted = len(inserted_ids)

            if inserted_ids and (
                self._nlp_service is not None or self.settings.should_enrich_on_ingest
            ):
                await session.flush()
                enricher = ArticleEnrichmentProcessor(
                    settings=self.settings,
                    nlp_service=self._nlp_service,
                    qdrant_client=self._qdrant_client,
                )
                enrich_stats = await enricher.enrich_articles_by_ids(session, inserted_ids)
                report.articles_enriched = enrich_stats.articles_enriched
                report.entities_linked = enrich_stats.entities_linked
                report.chunks_indexed = enrich_stats.chunks_indexed
                if enrich_stats.errors:
                    first_err = next(iter(enrich_stats.errors.values()))
                    report.source_errors["_nlp_enrichment"] = (
                        f"{len(enrich_stats.errors)} article(s) failed enrichment: {first_err}"
                    )

                clustered_active = self.settings.should_cluster_on_ingest
                if clustered_active:
                    cluster_svc = EventClusteringService(
                        settings=self.settings,
                        nlp_service=self._nlp_service,
                        qdrant_client=self._qdrant_client,
                    )
                    c_stats = await cluster_svc.cluster_articles(session, inserted_ids)
                    report.clusters_created = c_stats.clusters_created
                    report.clusters_merged = c_stats.clusters_merged
                    if c_stats.errors:
                        c_err = next(iter(c_stats.errors.values()))
                        report.source_errors["_event_clustering"] = (
                            f"{len(c_stats.errors)} cluster sync error(s): {c_err}"
                        )

                await self._prune_failed_orphan_articles(
                    session,
                    inserted_ids,
                    enrich_errors=set(enrich_stats.errors.keys()),
                    require_cluster=clustered_active,
                    report=report,
                )

        except Exception as exc:
            await session.rollback()
            report.status = "failed"
            report.source_errors["_pipeline"] = str(exc)
            logger.exception("ingestion_pipeline_failed", error=str(exc))
        finally:
            if own_client:
                await client.aclose()

        if report.source_errors and report.status == "completed":
            report.status = "completed_with_errors"

        total_attempted_fetches = report.candidates_fetched
        total_succeeded = report.vi_succeeded + report.en_succeeded
        if total_attempted_fetches > 0:
            report.parse_success_rate = round(total_succeeded / total_attempted_fetches, 4)

        report.duration_seconds = round(time.perf_counter() - t0, 3)

        persisted_error_details: dict[str, Any] = dict(report.source_errors)
        if report.rejection_reasons:
            persisted_error_details["_rejection_reasons"] = dict(report.rejection_reasons)

        finished_at = datetime.now(UTC)
        existing_run = await session.get(IngestionRun, eff_run_id)
        if existing_run is not None:
            existing_run.finished_at = finished_at
            existing_run.status = report.status
            existing_run.sources_attempted = report.sources_attempted
            existing_run.sources_succeeded = report.sources_succeeded
            existing_run.candidates_discovered = report.candidates_discovered
            existing_run.candidates_fetched = report.candidates_fetched
            existing_run.articles_inserted = report.articles_inserted
            existing_run.duplicates_skipped = report.duplicates_skipped
            existing_run.extraction_failures = report.extraction_failures
            existing_run.rejected_short_or_invalid = report.rejected_short_or_invalid
            existing_run.duration_ms = report.duration_seconds * 1000.0
            existing_run.error_details = persisted_error_details
        else:
            run_row = IngestionRun(
                id=eff_run_id,
                started_at=started_at,
                finished_at=finished_at,
                status=report.status,
                sources_attempted=report.sources_attempted,
                sources_succeeded=report.sources_succeeded,
                candidates_discovered=report.candidates_discovered,
                candidates_fetched=report.candidates_fetched,
                articles_inserted=report.articles_inserted,
                duplicates_skipped=report.duplicates_skipped,
                extraction_failures=report.extraction_failures,
                rejected_short_or_invalid=report.rejected_short_or_invalid,
                duration_ms=report.duration_seconds * 1000.0,
                error_details=persisted_error_details,
            )
            session.add(run_row)
        await session.commit()
        if (
            self.settings.news_importance_scoring_enabled
            and inserted_ids
            and report.status != "failed"
        ):
            from sqlalchemy.ext.asyncio import async_sessionmaker

            from src.retention.archive import score_articles

            try:
                await score_articles(
                    async_sessionmaker(session.bind, expire_on_commit=False),
                    self.settings,
                    ids=inserted_ids,
                    allow_llm=True,
                )
            except Exception as exc:
                # Committed ingestion is independent. Missing decisions retry hourly.
                logger.warning("retention_scoring_deferred", error_type=type(exc).__name__)
        return report

    async def _discover_all(
        self,
        sources: list[Source],
        client: httpx.AsyncClient,
        max_per_source: int,
        report: IngestionBatchReport,
    ) -> list[RawFeedCandidate]:
        async def _discover_one(
            source: Source,
        ) -> tuple[Source, list[RawFeedCandidate] | Exception]:
            try:
                items = await discover_source_candidates(source, client, max_items=max_per_source)
                return source, items
            except Exception as exc:
                return source, exc

        results = await asyncio.gather(*(_discover_one(src) for src in sources))
        discovered: list[RawFeedCandidate] = []
        now = datetime.now(UTC)

        for source, outcome in results:
            if isinstance(outcome, Exception):
                source.consecutive_failures += 1
                source.last_fetched_at = now
                report.source_errors[source.slug] = f"{type(outcome).__name__}: {outcome}"
                logger.warning(
                    "source_discovery_failed",
                    source=source.slug,
                    error=str(outcome),
                )
            else:
                source.consecutive_failures = 0
                source.last_fetched_at = now
                report.sources_succeeded += 1
                discovered.extend(outcome)

        return discovered

    async def _fetch_existing_urls(self, session: AsyncSession, urls: list[str]) -> set[str]:
        if not urls:
            return set()
        existing: set[str] = set()
        chunk_size = 200
        for i in range(0, len(urls), chunk_size):
            batch = urls[i : i + chunk_size]
            rows = (
                await session.scalars(
                    select(Article.canonical_url).where(Article.canonical_url.in_(batch))
                )
            ).all()
            existing.update(rows)
        return existing

    async def _fetch_and_extract_all(
        self,
        candidates: list[RawFeedCandidate],
        client: httpx.AsyncClient,
        report: IngestionBatchReport,
        *,
        ignore_age_limit: bool = False,
    ) -> list[CleanedArticlePayload]:
        global_sem = asyncio.Semaphore(self.settings.ingest_concurrency_global)
        host_sems: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(self.settings.ingest_concurrency_per_host)
        )
        host_last_ts: dict[str, float] = {}
        min_host_interval = 0.35

        async def _process(
            cand: RawFeedCandidate,
        ) -> tuple[RawFeedCandidate, CleanedArticlePayload | None, str]:
            host = (urlparse(cand.canonical_url).hostname or "unknown").lower()
            async with global_sem, host_sems[host]:
                if cand.prebuilt_content is None:
                    now_mono = time.monotonic()
                    last_ts = host_last_ts.get(host, 0.0)
                    wait_sec = min_host_interval - (now_mono - last_ts)
                    if wait_sec > 0:
                        await asyncio.sleep(wait_sec)
                    host_last_ts[host] = time.monotonic()
                try:
                    payload, status = await fetch_and_clean_candidate(
                        cand,
                        client,
                        self.settings.ingest_min_content_chars,
                        settings=self.settings,
                        ignore_age_limit=ignore_age_limit,
                    )
                    return cand, payload, status
                except Exception as exc:
                    logger.debug(
                        "article_fetch_failed",
                        url=cand.canonical_url,
                        error=str(exc),
                    )
                    return cand, None, "extraction_failed"

        outcomes = await asyncio.gather(*(_process(c) for c in candidates))
        payloads: list[CleanedArticlePayload] = []

        for cand, payload, status in outcomes:
            if cand.source_lang == "vi":
                report.vi_fetched += 1
            else:
                report.en_fetched += 1

            if payload is not None and status == "ok":
                if cand.source_lang == "vi":
                    report.vi_succeeded += 1
                else:
                    report.en_succeeded += 1
                payloads.append(payload)
            else:
                report.rejection_reasons[status] = report.rejection_reasons.get(status, 0) + 1
                if status in _EXTRACTION_FAILURE_STATUSES:
                    report.extraction_failures += 1
                else:
                    report.rejected_short_or_invalid += 1

        return payloads

    async def _filter_near_duplicates(
        self,
        session: AsyncSession,
        payloads: list[CleanedArticlePayload],
        report: IngestionBatchReport,
    ) -> list[CleanedArticlePayload]:
        if not payloads:
            return []

        cutoff = datetime.now(UTC) - timedelta(hours=72)
        recent_rows = (
            await session.execute(
                select(Article.canonical_url, Article.lang, Article.title, Article.clean_content)
                .where(Article.published_at >= cutoff)
                .order_by(Article.published_at.desc())
                .limit(600)
            )
        ).all()

        existing_urls: set[str] = {str(r[0]) for r in recent_rows}
        title_fps_by_lang: dict[str, set[str]] = defaultdict(set)
        simhashes_by_lang: dict[str, list[int]] = defaultdict(list)

        for _, row_lang, row_title, row_content in recent_rows:
            lang_key = str(row_lang)
            title_fps_by_lang[lang_key].add(normalized_title_fingerprint(str(row_title)))
            simhashes_by_lang[lang_key].append(compute_text_simhash(str(row_content)))

        max_hamming = self.settings.ingest_near_dup_hamming_max
        kept: list[CleanedArticlePayload] = []

        for p in payloads:
            if p.canonical_url in existing_urls:
                report.duplicates_skipped += 1
                report.rejection_reasons["near_duplicate"] = (
                    report.rejection_reasons.get("near_duplicate", 0) + 1
                )
                continue

            fp = p.title_fingerprint or normalized_title_fingerprint(p.title)
            sh = p.simhash if p.simhash is not None else compute_text_simhash(p.clean_content)

            is_near_dup = False
            if fp and fp in title_fps_by_lang[p.lang]:
                is_near_dup = True
            elif any(
                hamming_distance_64(sh, prev_sh) <= max_hamming
                for prev_sh in simhashes_by_lang[p.lang]
            ):
                is_near_dup = True

            if is_near_dup:
                report.duplicates_skipped += 1
                report.rejection_reasons["near_duplicate"] = (
                    report.rejection_reasons.get("near_duplicate", 0) + 1
                )
                continue

            existing_urls.add(p.canonical_url)
            if fp:
                title_fps_by_lang[p.lang].add(fp)
            simhashes_by_lang[p.lang].append(sh)
            kept.append(p)

        return kept

    async def _prune_failed_orphan_articles(
        self,
        session: AsyncSession,
        inserted_ids: list[UUID],
        *,
        enrich_errors: set[str],
        require_cluster: bool,
        report: IngestionBatchReport,
    ) -> None:
        if not inserted_ids:
            return

        rows = (
            await session.execute(
                select(Article.id, Article.chunk_count, Article.cluster_id).where(
                    Article.id.in_(inserted_ids)
                )
            )
        ).all()

        orphan_ids: list[UUID] = []
        for aid, chunk_count, cluster_id in rows:
            if (
                str(aid) in enrich_errors
                or int(chunk_count or 0) <= 0
                or (require_cluster and cluster_id is None)
            ):
                orphan_ids.append(aid)

        if not orphan_ids:
            return

        candidate_entity_ids = list(
            (
                await session.scalars(
                    select(ArticleEntity.entity_id)
                    .where(ArticleEntity.article_id.in_(orphan_ids))
                    .distinct()
                )
            ).all()
        )
        await session.execute(delete(ArticleEntity).where(ArticleEntity.article_id.in_(orphan_ids)))
        await session.execute(delete(Article).where(Article.id.in_(orphan_ids)))
        await session.flush()

        if candidate_entity_ids:
            await session.execute(
                delete(Entity).where(
                    Entity.id.in_(candidate_entity_ids),
                    ~exists(select(1).where(ArticleEntity.entity_id == Entity.id)),
                )
            )
            await session.flush()

        qdrant = self._qdrant_client
        own_qdrant = False
        try:
            if qdrant is None and self.settings.qdrant_url.strip():
                qdrant = AsyncQdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key or None,
                    timeout=5,
                    check_compatibility=False,
                )
                own_qdrant = True
            if qdrant is not None:
                await qdrant.delete(
                    collection_name=self.settings.qdrant_collection,
                    points_selector=Filter(
                        must=[
                            FieldCondition(
                                key="article_id",
                                match=MatchAny(any=[str(aid) for aid in orphan_ids]),
                            )
                        ]
                    ),
                )
        except Exception as exc:
            logger.warning(
                "orphan_qdrant_cleanup_skipped",
                count=len(orphan_ids),
                error=str(exc),
            )
        finally:
            if own_qdrant and qdrant is not None:
                await qdrant.close()

        pruned = len(orphan_ids)
        report.articles_inserted = max(0, report.articles_inserted - pruned)
        report.rejected_short_or_invalid += pruned
        report.rejection_reasons["enrichment_failed"] = (
            report.rejection_reasons.get("enrichment_failed", 0) + pruned
        )

    async def _persist_articles(
        self,
        session: AsyncSession,
        payloads: list[CleanedArticlePayload],
        report: IngestionBatchReport,
    ) -> list[UUID]:
        if not payloads:
            return []

        hashes = [p.content_hash for p in payloads]
        existing_hashes = set(
            (
                await session.scalars(
                    select(Article.content_hash).where(Article.content_hash.in_(hashes))
                )
            ).all()
        )

        rows_to_insert: list[dict[str, Any]] = []
        seen_batch_hashes: set[str] = set()
        now = datetime.now(UTC)

        for p in payloads:
            if p.content_hash in existing_hashes or p.content_hash in seen_batch_hashes:
                report.duplicates_skipped += 1
                continue
            seen_batch_hashes.add(p.content_hash)
            rows_to_insert.append(
                {
                    "id": uuid4(),
                    "source_id": p.source_id,
                    "cluster_id": None,
                    "canonical_url": p.canonical_url,
                    "content_hash": p.content_hash,
                    "lang": p.lang,
                    "title": p.title,
                    "lead_excerpt": p.lead_excerpt,
                    "clean_content": p.clean_content,
                    "author": p.author,
                    "published_at": p.published_at,
                    "ingested_at": now,
                    "topic": p.topic,
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.0,
                    "chunk_count": 0,
                }
            )

        if not rows_to_insert:
            return []

        candidate_urls = [str(r["canonical_url"]) for r in rows_to_insert]
        dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
        if dialect == "sqlite":
            stmt = sqlite_insert(Article).values(rows_to_insert).on_conflict_do_nothing()
            await session.execute(stmt)
        else:
            pg_stmt = pg_insert(Article).values(rows_to_insert).on_conflict_do_nothing()
            await session.execute(pg_stmt)

        persisted_ids = list(
            (
                await session.scalars(
                    select(Article.id).where(Article.canonical_url.in_(candidate_urls))
                )
            ).all()
        )
        proposed_id_set = {r["id"] for r in rows_to_insert}
        return [aid for aid in persisted_ids if aid in proposed_id_set]
