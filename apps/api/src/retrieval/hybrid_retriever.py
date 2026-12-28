import asyncio
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, cast

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Prefetch,
    Range,
    ScoredPoint,
    SparseVector,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings, get_settings
from src.core.retention import compute_retention_cutoff, ensure_utc, get_utc_now
from src.nlp.canonicalizer import EntityCanonicalizer
from src.nlp.schemas import HybridVectorEmbedding, RerankItem, SentimentLabel
from src.nlp.service import get_nlp_service
from src.retrieval.archive import ARCHIVE_TIERS, verified_archive_keys
from src.retrieval.context_formatter import format_untrusted_context_xml
from src.retrieval.schemas import (
    HybridRetrievalResult,
    LangCode,
    QueryPlan,
    RetrievalMode,
    RetrievalTelemetry,
    RetrievedSource,
    SearchFilters,
    SearchScopeDays,
)

logger = structlog.get_logger(__name__)
_RRF_CONSTANT_K = 60.0
_VALID_SENTIMENTS: frozenset[str] = frozenset({"positive", "neutral", "negative"})


class RetrievalNLPProtocol(Protocol):
    """Minimal async NLP interface required by HybridNewsRetriever."""

    canonicalizer: EntityCanonicalizer

    async def embed_texts_async(
        self, texts: list[str], batch_size: int = 8
    ) -> list[HybridVectorEmbedding]: ...

    async def rerank_async(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
        max_length: int | None = None,
    ) -> list[RerankItem]: ...


@dataclass(frozen=True)
class _CandidateChunk:
    point_id: str
    article_id: str
    cluster_id: str | None
    chunk_index: int
    lang: LangCode
    source_slug: str
    source_name: str
    title: str
    url: str
    published_at_ts: int
    published_at_iso: str
    topic: str
    sentiment_label: SentimentLabel
    excerpt: str
    rrf_score: float


def _ts_to_iso_utc(epoch_sec: int) -> str:
    if epoch_sec <= 0:
        return "1970-01-01T00:00:00Z"
    dt = datetime.fromtimestamp(epoch_sec, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_candidate(point_id: str, payload: dict[str, Any], rrf_score: float) -> _CandidateChunk:
    raw_lang = str(payload.get("lang", "en")).lower().strip()
    lang: LangCode = "vi" if raw_lang == "vi" else "en"

    raw_sent = str(payload.get("sentiment_label", "neutral")).lower().strip()
    sentiment: SentimentLabel = (
        cast(SentimentLabel, raw_sent) if raw_sent in _VALID_SENTIMENTS else "neutral"
    )

    raw_pub_ts = payload.get("published_at_ts", 0)
    pub_ts = int(raw_pub_ts) if isinstance(raw_pub_ts, int | float) else 0

    raw_chunk_idx = payload.get("chunk_index", 0)
    chunk_idx = int(raw_chunk_idx) if isinstance(raw_chunk_idx, int | float) else 0

    raw_cluster = payload.get("cluster_id")
    cluster_id = str(raw_cluster) if raw_cluster else None

    return _CandidateChunk(
        point_id=point_id,
        article_id=str(payload.get("article_id", point_id)),
        cluster_id=cluster_id,
        chunk_index=max(0, chunk_idx),
        lang=lang,
        source_slug=str(payload.get("source_slug", "unknown")),
        source_name=str(payload.get("source_name", "Unknown")),
        title=str(payload.get("title", "")).strip(),
        url=str(payload.get("url", "")).strip(),
        published_at_ts=pub_ts,
        published_at_iso=_ts_to_iso_utc(pub_ts),
        topic=str(payload.get("topic", "world")),
        sentiment_label=sentiment,
        excerpt=str(payload.get("chunk_text", "")).strip(),
        rrf_score=round(rrf_score, 6),
    )


def _search_cutoff(
    now: datetime, active_cutoff: datetime, filters: SearchFilters | None, scope: SearchScopeDays
) -> datetime:
    """A narrower explicit planner window wins over the selected scope."""
    cutoff = now - timedelta(days=scope) if scope in (14, 30) else active_cutoff
    if (
        filters is not None
        and filters.time_window_hours is not None
        and (scope == 7 or "time_window_hours" in filters.model_fields_set)
    ):
        return max(cutoff, now - timedelta(hours=filters.time_window_hours))
    return cutoff


def build_qdrant_filter(
    filters: SearchFilters | None,
    *,
    canonicalizer: EntityCanonicalizer,
    reference_time: datetime | None = None,
    retention_days: int = 7,
    search_scope_days: SearchScopeDays = 7,
    policy_version: str | None = None,
) -> tuple[Filter | None, list[str]]:
    """Keep active news accessible without archive metadata, including legacy points."""
    conditions: list[FieldCondition | Filter] = []
    now_utc = ensure_utc(reference_time) if reference_time is not None else get_utc_now()
    active_cutoff = compute_retention_cutoff(now_utc, retention_days=retention_days)
    effective_cutoff = _search_cutoff(
        now_utc, active_cutoff, filters, search_scope_days if policy_version else 7
    )

    cutoff_ts = int(effective_cutoff.timestamp())
    conditions.append(
        FieldCondition(
            key="published_at_ts",
            range=Range(gte=float(cutoff_ts)),
        )
    )

    if effective_cutoff < active_cutoff and policy_version is not None:
        conditions.append(
            Filter(
                should=[
                    FieldCondition(
                        key="published_at_ts", range=Range(gte=int(active_cutoff.timestamp()))
                    ),
                    Filter(
                        must=[
                            FieldCondition(
                                key="retain_until_ts", range=Range(gte=int(now_utc.timestamp()))
                            ),
                            # Check policy_version on returned payloads and again in SQL.
                            # Only indexed fields are allowed in strict Qdrant queries.
                            FieldCondition(
                                key="retention_tier", match=MatchAny(any=list(ARCHIVE_TIERS))
                            ),
                        ]
                    ),
                ]
            )
        )

    if filters is None:
        return Filter(must=list(conditions)), []

    if filters.topics:
        unique_topics = list(dict.fromkeys(filters.topics))
        if len(unique_topics) == 1:
            conditions.append(FieldCondition(key="topic", match=MatchValue(value=unique_topics[0])))
        else:
            conditions.append(FieldCondition(key="topic", match=MatchAny(any=unique_topics)))

    if filters.langs:
        unique_langs = list(dict.fromkeys(filters.langs))
        if len(unique_langs) == 1:
            conditions.append(FieldCondition(key="lang", match=MatchValue(value=unique_langs[0])))
        else:
            conditions.append(FieldCondition(key="lang", match=MatchAny(any=unique_langs)))

    if filters.sentiment_filter is not None:
        conditions.append(
            FieldCondition(
                key="sentiment_label",
                match=MatchValue(value=filters.sentiment_filter),
            )
        )

    if filters.cluster_id is not None:
        conditions.append(
            FieldCondition(
                key="cluster_id",
                match=MatchValue(value=str(filters.cluster_id)),
            )
        )

    resolved_entities = canonicalizer.resolve_filter_keys(filters.entities_normalized)
    if resolved_entities:
        conditions.append(
            FieldCondition(
                key="entities_normalized",
                match=MatchAny(any=resolved_entities),
            )
        )

    if not conditions:
        return None, resolved_entities

    return Filter(must=list(conditions)), resolved_entities


class HybridNewsRetriever:
    """Cross-lingual Qdrant Hybrid RRF + BGE-Reranker-v2-m3 ONNX INT8 retriever."""

    def __init__(
        self,
        settings: Settings | None = None,
        nlp_service: RetrievalNLPProtocol | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory = session_factory
        self._nlp_service = nlp_service
        self._external_qdrant = qdrant_client
        self._managed_qdrant: AsyncQdrantClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._verified_collections: set[str] = set()

    def _resolve_nlp(self) -> RetrievalNLPProtocol:
        if self._nlp_service is not None:
            return self._nlp_service
        return get_nlp_service()

    async def _resolve_qdrant(self) -> AsyncQdrantClient:
        """Return injected Qdrant client or loop-safe persistent HTTP client pool."""
        if self._external_qdrant is not None:
            return self._external_qdrant

        current_loop = asyncio.get_running_loop()
        if self._managed_qdrant is None or self._client_loop is not current_loop:
            if self._managed_qdrant is not None and self._client_loop is current_loop:
                await self._managed_qdrant.close()
            self._managed_qdrant = AsyncQdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key or None,
                timeout=15,
                check_compatibility=False,
            )
            self._client_loop = current_loop
            self._verified_collections.clear()
        return self._managed_qdrant

    async def aclose(self) -> None:
        """Close the internally managed Qdrant client pool if initialized."""
        if self._managed_qdrant is not None:
            try:
                await self._managed_qdrant.close()
            except Exception:  # noqa: S110
                pass
            self._managed_qdrant = None
            self._client_loop = None
            self._verified_collections.clear()

    async def retrieve_from_plan(
        self,
        *,
        user_question: str,
        plan: QueryPlan,
        search_scope_days: SearchScopeDays = 7,
        mode: RetrievalMode = "full_hybrid_rerank",
        top_k: int | None = None,
        top_n: int | None = None,
        max_chunks_per_article: int | None = None,
        min_rerank_score: float | None = None,
        reference_time: datetime | None = None,
    ) -> HybridRetrievalResult:
        """Convenience wrapper executing retrieval directly from a structured QueryPlan."""
        return await self.retrieve(
            user_question=user_question,
            query_vi=plan.query_vi,
            query_en=plan.query_en,
            filters=plan.filters,
            search_scope_days=search_scope_days,
            mode=mode,
            top_k=top_k,
            top_n=top_n,
            max_chunks_per_article=max_chunks_per_article,
            min_rerank_score=min_rerank_score,
            reference_time=reference_time,
        )

    async def retrieve(
        self,
        *,
        user_question: str,
        query_vi: str | None = None,
        query_en: str | None = None,
        filters: SearchFilters | None = None,
        search_scope_days: SearchScopeDays = 7,
        mode: RetrievalMode = "full_hybrid_rerank",
        top_k: int | None = None,
        top_n: int | None = None,
        max_chunks_per_article: int | None = None,
        min_rerank_score: float | None = None,
        reference_time: datetime | None = None,
    ) -> HybridRetrievalResult:
        """Execute cross-lingual retrieval under one of the 3 Ablation / Production modes."""
        t_start = time.perf_counter()
        nlp = self._resolve_nlp()

        eff_top_k = top_k if top_k is not None else self.settings.retrieval_rrf_top_k
        eff_top_n = top_n if top_n is not None else self.settings.retrieval_rerank_top_n
        eff_max_per_art = (
            max_chunks_per_article
            if max_chunks_per_article is not None
            else self.settings.retrieval_max_chunks_per_article
        )
        eff_min_score = (
            min_rerank_score
            if min_rerank_score is not None
            else self.settings.retrieval_min_rerank_score
        )
        per_branch_limit = max(self.settings.retrieval_rrf_per_branch_limit, eff_top_k)

        clean_question = unicodedata.normalize("NFC", user_question).strip()
        clean_vi = unicodedata.normalize("NFC", query_vi or clean_question).strip()
        clean_en = unicodedata.normalize("NFC", query_en or "").strip()

        now_utc = ensure_utc(reference_time) if reference_time is not None else get_utc_now()
        active_days = min(7, self.settings.news_retention_days)
        active_cutoff = compute_retention_cutoff(now_utc, retention_days=active_days)
        archive = self.settings.news_archive_search_enabled and search_scope_days in (14, 30)
        min_allowed_ts = int(
            _search_cutoff(
                now_utc, active_cutoff, filters, search_scope_days if archive else 7
            ).timestamp()
        )

        qdrant_filter, resolved_entities = build_qdrant_filter(
            filters,
            canonicalizer=nlp.canonicalizer,
            reference_time=now_utc,
            retention_days=active_days,
            search_scope_days=search_scope_days,
            policy_version=self.settings.news_retention_policy_version if archive else None,
        )

        if not clean_vi and not clean_en:
            empty_tel = RetrievalTelemetry(
                mode=mode,
                resolved_entity_keys=resolved_entities,
                total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )
            return HybridRetrievalResult(
                sources=[],
                untrusted_context_xml=format_untrusted_context_xml([]),
                telemetry=empty_tel,
            )

        qdrant = await self._resolve_qdrant()
        coll_name = self.settings.qdrant_collection
        if coll_name not in self._verified_collections:
            if not await qdrant.collection_exists(collection_name=coll_name):
                empty_tel = RetrievalTelemetry(
                    mode=mode,
                    resolved_entity_keys=resolved_entities,
                    total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                )
                return HybridRetrievalResult(
                    sources=[],
                    untrusted_context_xml=format_untrusted_context_xml([]),
                    telemetry=empty_tel,
                )
            self._verified_collections.add(coll_name)

        # 1. Batched BGE-M3 Query Embedding
        t_emb = time.perf_counter()
        if mode == "naive_dense":
            naive_q = clean_question or clean_vi
            embs = await nlp.embed_texts_async([naive_q], batch_size=1)
            vi_emb = embs[0]
            en_emb: HybridVectorEmbedding | None = None
        else:
            has_distinct_en = bool(clean_en) and clean_en.lower() != clean_vi.lower()
            texts_to_embed = [clean_vi, clean_en] if has_distinct_en else [clean_vi]
            embs = await nlp.embed_texts_async(texts_to_embed, batch_size=len(texts_to_embed))
            vi_emb = embs[0]
            en_emb = embs[1] if len(embs) > 1 else None
        embed_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)

        # 2. Qdrant Search (Naive Dense vs Parallel Bilingual Hybrid RRF)
        t_qdrant = time.perf_counter()
        vi_hits_count = 0
        en_hits_count = 0
        vi_points: list[ScoredPoint] = []
        en_points: list[ScoredPoint] = []

        if mode == "naive_dense":
            naive_limit = max(eff_top_n * eff_max_per_art + 4, eff_top_k)
            resp = await qdrant.query_points(
                collection_name=coll_name,
                query=vi_emb.dense,
                using="dense",
                query_filter=qdrant_filter,
                limit=naive_limit,
                with_payload=True,
                with_vectors=False,
            )
            vi_points = list(resp.points)
            vi_hits_count = len(vi_points)
            candidates = [
                _parse_candidate(
                    str(pt.id),
                    dict(pt.payload or {}),
                    float(pt.score),
                )
                for pt in vi_points
                if pt.payload
            ][:eff_top_k]
        else:
            if en_emb is not None:
                vi_points, en_points = await asyncio.gather(
                    self._query_rrf_branch(qdrant, vi_emb, qdrant_filter, per_branch_limit),
                    self._query_rrf_branch(qdrant, en_emb, qdrant_filter, per_branch_limit),
                )
            else:
                vi_points = await self._query_rrf_branch(
                    qdrant, vi_emb, qdrant_filter, per_branch_limit
                )
                en_points = []
            vi_hits_count = len(vi_points)
            en_hits_count = len(en_points)
            candidates = self._fuse_bilingual_rrf(vi_points, en_points, top_k=eff_top_k)

        qdrant_rrf_ms = round((time.perf_counter() - t_qdrant) * 1000.0, 2)

        # Drop empty-excerpt and out-of-window expired candidates defensively
        candidates = [c for c in candidates if c.excerpt and c.published_at_ts >= min_allowed_ts]
        if archive:
            cutoff_ts = int(active_cutoff.timestamp())
            # Also verify vector metadata locally when a stale replica ignores a filter.
            approved_points = set()
            for point in (*vi_points, *en_points):
                data = point.payload or {}
                until = data.get("retain_until_ts")
                if (
                    isinstance(until, int)
                    and until >= int(now_utc.timestamp())
                    and data.get("retention_tier") in ARCHIVE_TIERS
                    and data.get("policy_version") == self.settings.news_retention_policy_version
                ):
                    approved_points.add(str(point.id))
            valid = await verified_archive_keys(
                {
                    c.article_id
                    for c in candidates
                    if c.published_at_ts < cutoff_ts and c.point_id in approved_points
                },
                settings=self.settings,
                now=now_utc,
                scope=search_scope_days,
                session_factory=self._session_factory,
            )
            candidates = [
                c
                for c in candidates
                if c.published_at_ts >= cutoff_ts
                or (
                    c.point_id in approved_points
                    and (c.article_id, c.url, c.published_at_ts) in valid
                )
            ]
        vi_cand_count = sum(1 for c in candidates if c.lang == "vi")
        en_cand_count = sum(1 for c in candidates if c.lang == "en")

        # 3. Cross-Encoder Reranking (Config C) vs Direct Diversity Selection (Config A/B)
        rerank_ms = 0.0
        selected_pairs: list[tuple[_CandidateChunk, float]] = []

        if mode == "full_hybrid_rerank" and candidates:
            t_rerank = time.perf_counter()
            rerank_query = clean_question or clean_vi

            # Preserve Top-4 VI RRF + Top-4 EN RRF stratified representation inside the CPU
            # Cross-Encoder pool so single-branch EN hits are never starved by dual-branch noise.
            pool_limit = max(eff_top_n, self.settings.retrieval_rerank_pool_size)
            prerank_pool = self._build_stratified_prerank_pool(
                candidates,
                vi_points,
                en_points,
                pool_limit=pool_limit,
                max_per_article=eff_max_per_art,
            )

            max_chars = self.settings.retrieval_rerank_max_chars
            passages = [f"{c.title}\n{c.excerpt}"[:max_chars] for c in prerank_pool]
            reranked_items = await nlp.rerank_async(
                rerank_query,
                passages,
                top_k=len(prerank_pool),
                batch_size=4,
                max_length=self.settings.retrieval_rerank_max_tokens,
            )
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)

            scored_candidates = [
                (prerank_pool[item.index], round(float(item.score), 6))
                for item in reranked_items
                if 0 <= item.index < len(prerank_pool) and item.score >= eff_min_score
            ]
            # Preserve top reranked candidates on broad multi-topic cross-lingual synthesis
            # queries where Cross-Encoder sigmoid scores sit in [1e-5, eff_min_score).
            if not scored_candidates and prerank_pool and eff_min_score <= 0.01:
                scored_candidates = [
                    (prerank_pool[item.index], round(float(item.score), 6))
                    for item in reranked_items
                    if 0 <= item.index < len(prerank_pool) and item.score >= 1e-5
                ][: min(4, eff_top_n)]
            scored_candidates.sort(
                key=lambda pair: (-pair[1], -pair[0].rrf_score, -pair[0].published_at_ts)
            )
            selected_pairs = self._select_diverse_sources(
                scored_candidates,
                top_n=eff_top_n,
                max_per_article=eff_max_per_art,
            )
        else:
            unreranked = [(c, round(c.rrf_score, 4)) for c in candidates]
            selected_pairs = self._select_diverse_sources(
                unreranked,
                top_n=eff_top_n,
                max_per_article=eff_max_per_art,
            )

        sources = [
            RetrievedSource(
                citation_id=idx,
                article_id=cand.article_id,
                cluster_id=cand.cluster_id,
                chunk_index=cand.chunk_index,
                lang=cand.lang,
                source_slug=cand.source_slug,
                source_name=cand.source_name,
                title=cand.title,
                url=cand.url,
                published_at=cand.published_at_iso,
                topic=cand.topic,
                sentiment_label=cand.sentiment_label,
                rerank_score=score if mode == "full_hybrid_rerank" else 0.0,
                rrf_score=cand.rrf_score,
                excerpt=cand.excerpt,
            )
            for idx, (cand, score) in enumerate(selected_pairs, start=1)
        ]

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        telemetry = RetrievalTelemetry(
            mode=mode,
            filter_applied_strictly=qdrant_filter is not None,
            resolved_entity_keys=resolved_entities,
            vi_branch_hits=vi_hits_count,
            en_branch_hits=en_hits_count,
            fused_candidates=len(candidates),
            vi_candidates=vi_cand_count,
            en_candidates=en_cand_count,
            selected_count=len(sources),
            vi_selected=sum(1 for s in sources if s.lang == "vi"),
            en_selected=sum(1 for s in sources if s.lang == "en"),
            embed_ms=embed_ms,
            qdrant_rrf_ms=qdrant_rrf_ms,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
        )

        return HybridRetrievalResult(
            sources=sources,
            untrusted_context_xml=format_untrusted_context_xml(sources),
            telemetry=telemetry,
        )

    async def _query_rrf_branch(
        self,
        qdrant: AsyncQdrantClient,
        emb: HybridVectorEmbedding,
        qdrant_filter: Filter | None,
        limit: int,
    ) -> list[ScoredPoint]:
        """Run single-branch Dense + Sparse(IDF) Hybrid Search fused via Qdrant RRF."""
        prefetches: list[Prefetch] = [
            Prefetch(
                query=emb.dense,
                using="dense",
                filter=qdrant_filter,
                limit=limit,
            )
        ]
        if emb.sparse_indices and emb.sparse_values:
            prefetches.append(
                Prefetch(
                    query=SparseVector(
                        indices=emb.sparse_indices,
                        values=emb.sparse_values,
                    ),
                    using="sparse",
                    filter=qdrant_filter,
                    limit=limit,
                )
            )

        if len(prefetches) == 1:
            resp = await qdrant.query_points(
                collection_name=self.settings.qdrant_collection,
                query=emb.dense,
                using="dense",
                query_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            return list(resp.points)

        resp = await qdrant.query_points(
            collection_name=self.settings.qdrant_collection,
            prefetch=prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return list(resp.points)

    @staticmethod
    def _fuse_bilingual_rrf(
        vi_points: list[ScoredPoint],
        en_points: list[ScoredPoint],
        *,
        top_k: int,
    ) -> list[_CandidateChunk]:
        """Cross-Branch RRF deduplicating identical chunks while guaranteeing branch diversity."""
        rrf_scores: dict[str, float] = {}
        payload_by_id: dict[str, dict[str, Any]] = {}

        for branch in (vi_points, en_points):
            for rank_0, pt in enumerate(branch):
                if not pt.payload:
                    continue
                pid = str(pt.id)
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (
                    1.0 / (_RRF_CONSTANT_K + float(rank_0 + 1))
                )
                if pid not in payload_by_id:
                    payload_by_id[pid] = dict(pt.payload)

        parsed = [
            _parse_candidate(pid, payload_by_id[pid], score) for pid, score in rrf_scores.items()
        ]
        parsed.sort(key=lambda c: (-c.rrf_score, -c.published_at_ts, c.point_id))
        if len(parsed) <= top_k:
            return parsed

        cand_by_id = {c.point_id: c for c in parsed}
        guaranteed_quota = min(4, max(1, top_k // 2))
        kept_ids: set[str] = set()
        for branch in (vi_points, en_points):
            taken = 0
            for pt in branch:
                pid = str(pt.id)
                if pid not in cand_by_id or pid in kept_ids:
                    continue
                kept_ids.add(pid)
                taken += 1
                if taken >= guaranteed_quota or len(kept_ids) >= top_k:
                    break

        selected = [cand_by_id[c.point_id] for c in parsed if c.point_id in kept_ids]
        for cand in parsed:
            if len(selected) >= top_k:
                break
            if cand.point_id not in kept_ids:
                kept_ids.add(cand.point_id)
                selected.append(cand)
        selected.sort(key=lambda c: (-c.rrf_score, -c.published_at_ts, c.point_id))
        return selected

    @staticmethod
    def _build_stratified_prerank_pool(
        candidates: list[_CandidateChunk],
        vi_points: list[ScoredPoint],
        en_points: list[ScoredPoint],
        *,
        pool_limit: int,
        max_per_article: int,
    ) -> list[_CandidateChunk]:
        """Build reranker pool interleaving Top-N from VI & EN before RRF remainder fill."""
        cand_by_id = {c.point_id: c for c in candidates}
        per_art_cap = max_per_article + 1
        branch_quota = min(4, max(1, pool_limit // 2))

        pool: list[_CandidateChunk] = []
        used_ids: set[str] = set()
        art_counts: dict[str, int] = {}

        def _try_take(pid: str) -> bool:
            cand = cand_by_id.get(pid)
            if cand is None or pid in used_ids:
                return False
            seen_art = art_counts.get(cand.article_id, 0)
            if seen_art >= per_art_cap:
                return False
            used_ids.add(pid)
            art_counts[cand.article_id] = seen_art + 1
            pool.append(cand)
            return True

        vi_idx = 0
        en_idx = 0
        vi_taken = 0
        en_taken = 0
        while len(pool) < pool_limit and (
            (vi_taken < branch_quota and vi_idx < len(vi_points))
            or (en_taken < branch_quota and en_idx < len(en_points))
        ):
            while vi_taken < branch_quota and vi_idx < len(vi_points):
                pid = str(vi_points[vi_idx].id)
                vi_idx += 1
                if _try_take(pid):
                    vi_taken += 1
                    break
            if len(pool) >= pool_limit:
                break
            while en_taken < branch_quota and en_idx < len(en_points):
                pid = str(en_points[en_idx].id)
                en_idx += 1
                if _try_take(pid):
                    en_taken += 1
                    break

        for cand in candidates:
            if len(pool) >= pool_limit:
                break
            _try_take(cand.point_id)
        return pool

    @staticmethod
    def _select_diverse_sources(
        ordered_candidates: list[tuple[_CandidateChunk, float]],
        *,
        top_n: int,
        max_per_article: int,
    ) -> list[tuple[_CandidateChunk, float]]:
        """Enforce <= max_per_article chunks per article while preserving rank order."""
        selected: list[tuple[_CandidateChunk, float]] = []
        per_article_counts: dict[str, int] = {}

        for cand, score in ordered_candidates:
            used = per_article_counts.get(cand.article_id, 0)
            if used >= max_per_article:
                continue
            per_article_counts[cand.article_id] = used + 1
            selected.append((cand, score))
            if len(selected) >= top_n:
                break

        return selected
