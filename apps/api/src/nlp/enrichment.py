import asyncio
from datetime import UTC
from uuid import NAMESPACE_URL, UUID, uuid5

import numpy as np
import structlog
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointIdsList, PointStruct, SparseVector
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings, get_settings
from src.db.models import Article, ArticleEntity, Entity, EventCluster, Source
from src.nlp.schemas import ArticleEnrichmentResult, ExtractedEntity
from src.nlp.service import NLPInferenceProtocol, get_nlp_service
from src.vector.qdrant_setup import ensure_qdrant_collection

logger = structlog.get_logger(__name__)


class EnrichmentBatchStats(BaseModel):
    """Telemetry for NLP enrichment & Qdrant hybrid indexing across a batch of articles."""

    articles_attempted: int = 0
    articles_enriched: int = 0
    entities_linked: int = 0
    orphan_entities_pruned: int = 0
    chunks_indexed: int = 0
    errors: dict[str, str] = Field(default_factory=dict)


def make_chunk_point_id(article_id: UUID | str, chunk_index: int) -> str:
    """Deterministic UUIDv5 point identifier ensuring 100% idempotent Qdrant upserts."""
    return str(uuid5(NAMESPACE_URL, f"{article_id}:{chunk_index}"))


def encode_embedding_bytes(vec: list[float]) -> bytes:
    """Pack a 1024-d float vector into compact little-endian float32 bytes (4,096 B)."""
    arr = np.asarray(vec, dtype="<f4")
    return arr.tobytes()


def decode_embedding_bytes(raw: bytes) -> np.ndarray:
    """Unpack little-endian float32 bytes back into a 1-D numpy float32 array."""
    return np.frombuffer(raw, dtype="<f4").copy()


class ArticleEnrichmentProcessor:
    """Orchestrates ONNX NLP enrichment and SAVEPOINT-isolated persistence into PG + Qdrant."""

    def __init__(
        self,
        settings: Settings | None = None,
        nlp_service: NLPInferenceProtocol | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._nlp_service = nlp_service
        self._external_qdrant = qdrant_client

    def _resolve_nlp(self) -> NLPInferenceProtocol:
        return self._nlp_service if self._nlp_service is not None else get_nlp_service()

    async def enrich_articles_by_ids(
        self,
        session: AsyncSession,
        article_ids: list[UUID] | None = None,
        *,
        only_unenriched: bool = False,
        limit: int | None = None,
        skip_qdrant: bool = False,
        prune_orphan_entities: bool = False,
    ) -> EnrichmentBatchStats:
        """Enrich target articles with per-article SAVEPOINT isolation and Qdrant consistency."""
        stats = EnrichmentBatchStats()
        stmt = select(Article).order_by(Article.published_at.desc())
        if article_ids is not None:
            if not article_ids:
                return stats
            stmt = stmt.where(Article.id.in_(article_ids))
        if only_unenriched:
            stmt = stmt.where(Article.chunk_count == 0)
        if limit is not None:
            stmt = stmt.limit(limit)

        articles = list((await session.scalars(stmt)).all())
        if not articles:
            if prune_orphan_entities:
                stats.orphan_entities_pruned = await self._prune_orphan_entities(session)
                await session.commit()
            return stats

        had_prior_chunks = any(a.chunk_count > 0 for a in articles)

        source_ids = {a.source_id for a in articles}
        sources_map = {
            s.id: s
            for s in (await session.scalars(select(Source).where(Source.id.in_(source_ids)))).all()
        }

        own_qdrant = False
        qdrant: AsyncQdrantClient | None = None
        if not skip_qdrant:
            if self._external_qdrant is not None:
                qdrant = self._external_qdrant
            else:
                qdrant = AsyncQdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key or None,
                    timeout=15,
                    check_compatibility=False,
                )
                own_qdrant = True

        try:
            if qdrant is not None:
                await ensure_qdrant_collection(qdrant, self.settings.qdrant_collection)

            nlp = self._resolve_nlp()
            sem = asyncio.Semaphore(self.settings.nlp_worker_concurrency)

            async def _infer_one(
                art: Article,
            ) -> tuple[Article, Source | None, ArticleEnrichmentResult | Exception]:
                src = sources_map.get(art.source_id)
                src_name = src.name if src is not None else "Unknown"
                async with sem:
                    try:
                        res = await nlp.enrich_article_async(
                            title=art.title,
                            clean_content=art.clean_content,
                            lead_excerpt=art.lead_excerpt,
                            source_name=src_name,
                            lang=art.lang,
                            published_at=art.published_at,
                        )
                        return art, src, res
                    except Exception as exc:
                        return art, src, exc

            inference_outcomes = await asyncio.gather(*(_infer_one(a) for a in articles))
            stats.articles_attempted = len(articles)

            for article, src, outcome in inference_outcomes:
                if isinstance(outcome, Exception):
                    stats.errors[str(article.id)] = f"{type(outcome).__name__}: {outcome}"
                    logger.warning(
                        "article_nlp_inference_failed",
                        article_id=str(article.id),
                        error=str(outcome),
                    )
                    continue

                old_chunk_count = article.chunk_count
                qdrant_upserted = False
                try:
                    # 1. Upsert Qdrant first so Qdrant errors never leave partial SQL state
                    if qdrant is not None:
                        await self._upsert_qdrant_chunks(
                            qdrant=qdrant,
                            article=article,
                            source=src,
                            enrichment=outcome,
                            old_chunk_count=old_chunk_count,
                        )
                        qdrant_upserted = True

                    # 2. Per-article SAVEPOINT isolates SQL errors to this article alone
                    async with session.begin_nested():
                        old_sent = article.sentiment_label
                        new_sent = outcome.sentiment.label
                        linked_count = await self._upsert_entities_for_article(
                            session, article.id, outcome.entities
                        )
                        if article.cluster_id is not None and old_sent != new_sent:
                            c_row = await session.get(EventCluster, article.cluster_id)
                            if c_row is not None:
                                if old_sent == "positive":
                                    c_row.sentiment_pos_count = max(
                                        0, c_row.sentiment_pos_count - 1
                                    )
                                elif old_sent == "negative":
                                    c_row.sentiment_neg_count = max(
                                        0, c_row.sentiment_neg_count - 1
                                    )
                                else:
                                    c_row.sentiment_neu_count = max(
                                        0, c_row.sentiment_neu_count - 1
                                    )

                                if new_sent == "positive":
                                    c_row.sentiment_pos_count += 1
                                elif new_sent == "negative":
                                    c_row.sentiment_neg_count += 1
                                else:
                                    c_row.sentiment_neu_count += 1

                        article.sentiment_label = new_sent
                        article.sentiment_score = round(outcome.sentiment.score, 4)
                        article.chunk_count = len(outcome.chunks)
                        if outcome.title_lead_dense_embedding:
                            article.event_embedding = encode_embedding_bytes(
                                outcome.title_lead_dense_embedding
                            )
                        await session.flush()

                    stats.articles_enriched += 1
                    stats.entities_linked += linked_count
                    stats.chunks_indexed += len(outcome.chunks)
                except Exception as exc:
                    stats.errors[str(article.id)] = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "article_enrichment_persist_failed",
                        article_id=str(article.id),
                        error=str(exc),
                    )
                    # Roll back newly added Qdrant points if initial SQL persistence failed
                    if qdrant_upserted and qdrant is not None and old_chunk_count == 0:
                        rollback_ids: list[int | str] = [
                            make_chunk_point_id(article.id, c.chunk_index) for c in outcome.chunks
                        ]
                        try:
                            await qdrant.delete(
                                collection_name=self.settings.qdrant_collection,
                                points_selector=PointIdsList(points=rollback_ids),
                                wait=True,
                            )
                        except Exception:  # noqa: S110
                            pass

            if prune_orphan_entities or had_prior_chunks:
                stats.orphan_entities_pruned = await self._prune_orphan_entities(session)

            await session.commit()
        finally:
            if own_qdrant and qdrant is not None:
                await qdrant.close()

        return stats

    async def _prune_orphan_entities(self, session: AsyncSession) -> int:
        referenced_subq = select(ArticleEntity.entity_id).distinct()
        res = await session.execute(delete(Entity).where(Entity.id.notin_(referenced_subq)))
        return int(getattr(res, "rowcount", 0) or 0)

    async def _upsert_entities_for_article(
        self,
        session: AsyncSession,
        article_id: UUID,
        entities: list[ExtractedEntity],
    ) -> int:
        if not entities:
            await session.execute(
                delete(ArticleEntity).where(ArticleEntity.article_id == article_id)
            )
            return 0

        dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
        curated = [e for e in entities if e.is_curated]
        uncurated = [e for e in entities if not e.is_curated]

        # Curated dictionary entities refresh canonical_name & entity_type if previously mis-typed
        if curated:
            c_rows = [
                {
                    "canonical_name": e.canonical_name,
                    "normalized_key": e.normalized_key,
                    "entity_type": e.entity_type,
                }
                for e in curated
            ]
            if dialect == "sqlite":
                sc_stmt = sqlite_insert(Entity).values(c_rows)
                sc_stmt = sc_stmt.on_conflict_do_update(
                    index_elements=["normalized_key"],
                    set_={
                        "canonical_name": sc_stmt.excluded.canonical_name,
                        "entity_type": sc_stmt.excluded.entity_type,
                    },
                )
                await session.execute(sc_stmt)
            else:
                pc_stmt = pg_insert(Entity).values(c_rows)
                pc_stmt = pc_stmt.on_conflict_do_update(
                    index_elements=["normalized_key"],
                    set_={
                        "canonical_name": pc_stmt.excluded.canonical_name,
                        "entity_type": pc_stmt.excluded.entity_type,
                    },
                )
                await session.execute(pc_stmt)

        if uncurated:
            u_rows = [
                {
                    "canonical_name": e.canonical_name,
                    "normalized_key": e.normalized_key,
                    "entity_type": e.entity_type,
                }
                for e in uncurated
            ]
            if dialect == "sqlite":
                su_stmt = sqlite_insert(Entity).values(u_rows)
                su_stmt = su_stmt.on_conflict_do_nothing(index_elements=["normalized_key"])
                await session.execute(su_stmt)
            else:
                pu_stmt = pg_insert(Entity).values(u_rows)
                pu_stmt = pu_stmt.on_conflict_do_nothing(index_elements=["normalized_key"])
                await session.execute(pu_stmt)

        norm_keys = [e.normalized_key for e in entities]
        db_entities = (
            await session.execute(
                select(Entity.normalized_key, Entity.id).where(Entity.normalized_key.in_(norm_keys))
            )
        ).all()
        key_to_id: dict[str, int] = {str(k): int(eid) for k, eid in db_entities}

        kept_eids: list[int] = []
        link_rows = []
        for ent in entities:
            eid = key_to_id.get(ent.normalized_key)
            if eid is None:
                continue
            kept_eids.append(eid)
            link_rows.append(
                {
                    "article_id": article_id,
                    "entity_id": eid,
                    "mention_text": ent.mention_text,
                    "confidence": ent.confidence,
                }
            )

        # Remove stale ArticleEntity links from prior enrichments that are no longer valid
        if kept_eids:
            await session.execute(
                delete(ArticleEntity).where(
                    ArticleEntity.article_id == article_id,
                    ArticleEntity.entity_id.notin_(kept_eids),
                )
            )
        else:
            await session.execute(
                delete(ArticleEntity).where(ArticleEntity.article_id == article_id)
            )
            return 0

        if dialect == "sqlite":
            sl_stmt = sqlite_insert(ArticleEntity).values(link_rows)
            sl_stmt = sl_stmt.on_conflict_do_update(
                index_elements=["article_id", "entity_id"],
                set_={
                    "mention_text": sl_stmt.excluded.mention_text,
                    "confidence": sl_stmt.excluded.confidence,
                },
            )
            await session.execute(sl_stmt)
        else:
            pl_stmt = pg_insert(ArticleEntity).values(link_rows)
            pl_stmt = pl_stmt.on_conflict_do_update(
                index_elements=["article_id", "entity_id"],
                set_={
                    "mention_text": pl_stmt.excluded.mention_text,
                    "confidence": pl_stmt.excluded.confidence,
                },
            )
            await session.execute(pl_stmt)

        return len(link_rows)

    async def _upsert_qdrant_chunks(
        self,
        *,
        qdrant: AsyncQdrantClient,
        article: Article,
        source: Source | None,
        enrichment: ArticleEnrichmentResult,
        old_chunk_count: int,
    ) -> None:
        pub_dt = article.published_at
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=UTC)
        else:
            pub_dt = pub_dt.astimezone(UTC)
        published_ts = int(pub_dt.timestamp())

        source_slug = source.slug if source is not None else "unknown"
        source_name = source.name if source is not None else "Unknown"
        entity_keys = [e.normalized_key for e in enrichment.entities]
        cluster_id_val = str(article.cluster_id) if article.cluster_id is not None else None

        points: list[PointStruct] = []
        for chunk in enrichment.chunks:
            point_id = make_chunk_point_id(article.id, chunk.chunk_index)
            payload = {
                "article_id": str(article.id),
                "cluster_id": cluster_id_val,
                "chunk_index": chunk.chunk_index,
                "lang": article.lang,
                "source_slug": source_slug,
                "source_name": source_name,
                "title": article.title,
                "url": article.canonical_url,
                "published_at_ts": published_ts,
                "topic": article.topic,
                "sentiment_label": enrichment.sentiment.label,
                "sentiment_score": round(enrichment.sentiment.score, 4),
                "entities_normalized": entity_keys,
                "chunk_text": chunk.chunk_text,
            }
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": chunk.embedding.dense,
                        "sparse": SparseVector(
                            indices=chunk.embedding.sparse_indices,
                            values=chunk.embedding.sparse_values,
                        ),
                    },
                    payload=payload,
                )
            )

        if points:
            await qdrant.upsert(
                collection_name=self.settings.qdrant_collection,
                points=points,
                wait=True,
            )

        if old_chunk_count > len(enrichment.chunks):
            stale_ids: list[int | str] = [
                make_chunk_point_id(article.id, idx)
                for idx in range(len(enrichment.chunks), old_chunk_count)
            ]
            await qdrant.delete(
                collection_name=self.settings.qdrant_collection,
                points_selector=PointIdsList(points=stale_ids),
                wait=True,
            )
