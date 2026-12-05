from datetime import UTC, datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.core.config import get_settings
from src.db.base import Base
from src.db.models import Article, ArticleEntity, Entity, EventCluster, Source
from src.nlp.canonicalizer import EntityCanonicalizer
from src.nlp.clustering import (
    EventClusteringService,
    compute_event_similarity,
    compute_weighted_entity_overlap,
    evaluate_pairwise_clustering,
)
from src.nlp.enrichment import (
    ArticleEnrichmentProcessor,
    decode_embedding_bytes,
    encode_embedding_bytes,
)
from src.nlp.schemas import (
    ArticleEnrichmentResult,
    EnrichedChunk,
    ExtractedEntity,
    HybridVectorEmbedding,
    SentimentPrediction,
)
from src.nlp.service import get_nlp_service
from src.nlp.title_translator import build_vietnamese_cluster_title
from src.vector.qdrant_setup import ensure_qdrant_collection


def _unit_vec(seed: int, perturb: float = 0.0, base: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if base is None:
        v = rng.standard_normal(1024)
    else:
        noise = rng.standard_normal(1024)
        noise = noise / np.linalg.norm(noise)
        v = (1.0 - perturb) * base + perturb * noise
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_event_similarity_temporal_cutoff_and_cosine_guards() -> None:
    t0 = datetime(2026, 11, 26, 8, 0, tzinfo=UTC)
    v_base = _unit_vec(101)
    v_close = _unit_vec(102, perturb=0.08, base=v_base)
    v_unrelated = _unit_vec(999)

    # 1. Same event within 4h + shared high-specificity entities -> > 0.78
    s_same = compute_event_similarity(
        vec_a=v_close,
        entities_a={"nvidia", "tsmc", "dai_loan"},
        time_a=t0 + timedelta(hours=4),
        centroid_k=v_base,
        entities_k={"nvidia", "tsmc", "jensen_huang"},
        time_k=t0,
    )
    assert s_same >= 0.78

    # 2. > 72h hard temporal cutoff -> strictly 0.0 even with identical vectors & entities
    s_expired = compute_event_similarity(
        vec_a=v_base,
        entities_a={"nvidia", "tsmc"},
        time_a=t0 + timedelta(hours=72, minutes=5),
        centroid_k=v_base,
        entities_k={"nvidia", "tsmc"},
        time_k=t0,
    )
    assert s_expired == 0.0

    # 3. Cosine floor (< 0.68) blocks unrelated articles sharing identical entities
    s_diff_event = compute_event_similarity(
        vec_a=v_unrelated,
        entities_a={"nvidia", "viet_nam"},
        time_a=t0 + timedelta(hours=1),
        centroid_k=v_base,
        entities_k={"nvidia", "viet_nam"},
        time_k=t0,
    )
    assert s_diff_event == 0.0

    # 4. Broad-country-only overlap ("hoa_ky") is capped at <= 0.35 instead of 1.0
    broad_only = compute_weighted_entity_overlap({"hoa_ky"}, {"hoa_ky"})
    specific_match = compute_weighted_entity_overlap({"nvidia"}, {"nvidia"})
    assert broad_only is not None and broad_only <= 0.35
    assert specific_match == 1.0

    # 5. Zero-entity fallback allows high-cosine (>= 0.75) pairs to merge while blocking 0.70
    v_zero_ok = _unit_vec(202, perturb=0.05, base=v_base)
    s_zero_ok = compute_event_similarity(
        vec_a=v_zero_ok,
        entities_a=set(),
        time_a=t0 + timedelta(hours=2),
        centroid_k=v_base,
        entities_k={"nvidia"},
        time_k=t0,
    )
    assert s_zero_ok >= 0.78

    # 6. Rolling horizon guard: blocks >108h from first_seen even if <72h from last_updated
    s_chained = compute_event_similarity(
        vec_a=v_base,
        entities_a={"nvidia", "tsmc"},
        time_a=t0 + timedelta(hours=112),
        centroid_k=v_base,
        entities_k={"nvidia", "tsmc"},
        time_k=t0 + timedelta(hours=60),
        first_seen_k=t0,
        window_hours=72.0,
        max_cluster_span_hours=108.0,
    )
    assert s_chained == 0.0


def test_gazetteer_disambiguation_and_vietnamese_cluster_titles() -> None:
    canon = EntityCanonicalizer()
    # Curated tech/institution names missed by NER must be rescued, while "Minh Đức" != Germany
    spans = canon.extract_gazetteer_matches(
        "Chuyên gia Minh Đức và Anh Tuấn phân tích mô hình OpenAI cùng SpaceX Starlink."
    )
    entities = canon.deduplicate_and_canonicalize(spans)
    keys = {e.normalized_key for e in entities}
    assert "openai" in keys
    assert "spacex" in keys
    assert "starlink" in keys
    assert "duc" not in keys
    assert "vuong_quoc_anh" not in keys

    en_title = build_vietnamese_cluster_title(
        "Federal Reserve holds benchmark interest rates steady in the United States",
        "en",
        [
            ExtractedEntity(
                mention_text="Federal Reserve",
                canonical_name="Cục Dự trữ Liên bang Mỹ (Fed)",
                normalized_key="fed",
                entity_type="organization",
                confidence=0.95,
                is_curated=True,
            ),
            ExtractedEntity(
                mention_text="United States",
                canonical_name="Hoa Kỳ",
                normalized_key="hoa_ky",
                entity_type="location",
                confidence=0.95,
                is_curated=True,
            ),
        ],
    )
    assert en_title.startswith("[Quốc tế]")
    assert "Cục Dự trữ Liên bang Mỹ (Fed)" in en_title
    assert "giữ nguyên lãi suất điều hành" in en_title

    # Strip outer balanced quotes on VI headlines and portal section eyebrows on EN headlines
    quoted_vi = build_vietnamese_cluster_title(
        "'Chứng khoán phải là kênh huy động vốn trung, dài hạn'", "vi"
    )
    assert quoted_vi == "Chứng khoán phải là kênh huy động vốn trung, dài hạn"
    eyebrow_en = build_vietnamese_cluster_title(
        "Tech German software major SAP weighs cutting 10,000 jobs", "en"
    )
    assert eyebrow_en.startswith("[Quốc tế] German software major SAP")


@pytest.mark.asyncio
async def test_event_clustering_en_to_vi_promotion_and_qdrant_sync() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON"))
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False)
    mem_qdrant = AsyncQdrantClient(location=":memory:")
    settings = get_settings()
    await ensure_qdrant_collection(mem_qdrant, settings.qdrant_collection)

    v_evt1_en = _unit_vec(501)
    v_evt1_vi = _unit_vec(502, perturb=0.06, base=v_evt1_en)
    v_evt2_vi = _unit_vec(777)

    t0 = datetime(2026, 11, 27, 2, 0, tzinfo=UTC)
    try:
        async with factory() as session:
            s_en = Source(
                slug="cnbc-test",
                name="CNBC",
                feed_url="https://cnbc.local/rss",
                default_topic="tech_ai",
                lang="en",
            )
            s_vi = Source(
                slug="vne-test",
                name="VnExpress",
                feed_url="https://vne.local/rss",
                default_topic="tech_ai",
                lang="vi",
            )
            session.add_all([s_en, s_vi])
            await session.flush()

            ent_spacex = Entity(
                canonical_name="SpaceX",
                normalized_key="spacex",
                entity_type="organization",
            )
            session.add(ent_spacex)
            await session.flush()

            a1 = Article(
                id=uuid4(),
                source_id=s_en.id,
                canonical_url="https://cnbc.local/starlink-1",
                title="SpaceX launches Starlink pilot in Vietnam",
                clean_content="SpaceX satellite broadband arrives in Vietnam.",
                lead_excerpt="SpaceX satellite broadband arrives in Vietnam.",
                lang="en",
                published_at=t0,
                topic="tech_ai",
                sentiment_label="positive",
                sentiment_score=0.92,
                content_hash="a" * 64,
                chunk_count=1,
                event_embedding=encode_embedding_bytes(v_evt1_en.tolist()),
            )
            a2 = Article(
                id=uuid4(),
                source_id=s_vi.id,
                canonical_url="https://vne.local/starlink-2",
                title="SpaceX chính thức thí điểm Internet vệ tinh Starlink tại Việt Nam",
                clean_content="Dịch vụ Internet vệ tinh tầm thấp bắt đầu kết nối vùng sâu.",
                lead_excerpt="Dịch vụ Internet vệ tinh tầm thấp bắt đầu kết nối vùng sâu.",
                lang="vi",
                published_at=t0 + timedelta(hours=3),
                topic="tech_ai",
                sentiment_label="neutral",
                sentiment_score=0.88,
                content_hash="b" * 64,
                chunk_count=1,
                event_embedding=encode_embedding_bytes(v_evt1_vi.tolist()),
            )
            a3 = Article(
                id=uuid4(),
                source_id=s_vi.id,
                canonical_url="https://vne.local/other-3",
                title="Giá cà phê Tây Nguyên lập đỉnh mới đầu vụ thu hoạch",
                clean_content="Nông dân Đắk Lắk phấn khởi vì giá xuất khẩu tăng cao.",
                lead_excerpt="Nông dân Đắk Lắk phấn khởi vì giá xuất khẩu tăng cao.",
                lang="vi",
                published_at=t0 + timedelta(hours=5),
                topic="business",
                sentiment_label="positive",
                sentiment_score=0.90,
                content_hash="c" * 64,
                chunk_count=1,
                event_embedding=encode_embedding_bytes(v_evt2_vi.tolist()),
            )
            session.add_all([a1, a2, a3])
            await session.flush()
            session.add_all(
                [
                    ArticleEntity(
                        article_id=a1.id,
                        entity_id=ent_spacex.id,
                        mention_text="SpaceX",
                        confidence=0.95,
                    ),
                    ArticleEntity(
                        article_id=a2.id,
                        entity_id=ent_spacex.id,
                        mention_text="SpaceX",
                        confidence=0.96,
                    ),
                ]
            )
            await session.commit()

            await mem_qdrant.upsert(
                collection_name=settings.qdrant_collection,
                points=[
                    PointStruct(
                        id=str(art.id),
                        vector={
                            "dense": v_evt1_en.tolist(),
                            "sparse": SparseVector(indices=[10], values=[0.5]),
                        },
                        payload={"article_id": str(art.id), "cluster_id": None},
                    )
                    for art in (a1, a2, a3)
                ],
                wait=True,
            )

        svc = EventClusteringService(settings=settings, qdrant_client=mem_qdrant)
        async with factory() as session:
            stats = await svc.cluster_articles(session)
            clusters = list((await session.scalars(select(EventCluster))).all())
            arts = {a.canonical_url: a for a in (await session.scalars(select(Article))).all()}

        assert stats.articles_processed == 3
        assert stats.clusters_created == 2
        assert stats.clusters_merged == 1
        assert stats.vi_titles_promoted == 1
        assert stats.qdrant_articles_synced == 3

        scrolled, _ = await mem_qdrant.scroll(
            collection_name=settings.qdrant_collection, limit=10, with_payload=True
        )
        q_cluster_by_aid = {
            str(p.payload["article_id"]): str(p.payload["cluster_id"])
            for p in scrolled
            if p.payload
        }
        assert q_cluster_by_aid[str(arts["https://cnbc.local/starlink-1"].id)] == str(
            arts["https://cnbc.local/starlink-1"].cluster_id
        )
        assert q_cluster_by_aid[str(arts["https://vne.local/starlink-2"].id)] == str(
            arts["https://vne.local/starlink-2"].cluster_id
        )

        assert arts["https://cnbc.local/starlink-1"].cluster_id is not None
        assert (
            arts["https://cnbc.local/starlink-1"].cluster_id
            == arts["https://vne.local/starlink-2"].cluster_id
        )
        assert (
            arts["https://cnbc.local/starlink-1"].cluster_id
            != arts["https://vne.local/other-3"].cluster_id
        )

        bilingual_cluster = next(c for c in clusters if c.en_article_count == 1)
        assert bilingual_cluster.vi_article_count == 1
        assert bilingual_cluster.sentiment_pos_count == 1
        assert bilingual_cluster.sentiment_neu_count == 1
        assert bilingual_cluster.sentiment_neg_count == 0
        # Native VI headline promoted over initial '[Quốc tế]' fallback!
        assert not bilingual_cluster.canonical_title_vi.startswith("[Quốc tế]")
        assert "Starlink" in bilingual_cluster.canonical_title_vi
        assert bilingual_cluster.summary_vi is not None
        c_vec = decode_embedding_bytes(bilingual_cluster.centroid_embedding)
        assert abs(float(np.linalg.norm(c_vec)) - 1.0) < 1e-4

        # Rerun without rebuild_all should be a strict no-op (0 new clusters)
        async with factory() as session:
            stats_noop = await svc.cluster_articles(session)
        assert stats_noop.articles_processed == 0

        # Re-enriching an already-clustered article when sentiment flips updates cluster counters!
        class _FlipNegNLP:
            async def enrich_article_async(self, **kwargs: object) -> ArticleEnrichmentResult:
                return ArticleEnrichmentResult(
                    sentiment=SentimentPrediction(
                        label="negative",
                        score=0.91,
                        probabilities={"negative": 0.91, "neutral": 0.06, "positive": 0.03},
                    ),
                    entities=[],
                    title_lead_dense_embedding=v_evt1_en.tolist(),
                    chunks=[
                        EnrichedChunk(
                            chunk_index=0,
                            chunk_text="SpaceX satellite update.",
                            contextualized_text="[EN] SpaceX satellite update.",
                            token_count=10,
                            embedding=HybridVectorEmbedding(
                                dense=v_evt1_en.tolist(),
                                sparse_indices=[10],
                                sparse_values=[0.5],
                            ),
                        )
                    ],
                )

        proc = ArticleEnrichmentProcessor(
            settings=settings,
            nlp_service=_FlipNegNLP(),  # type: ignore[arg-type]
            qdrant_client=mem_qdrant,
        )
        async with factory() as session:
            await proc.enrich_articles_by_ids(session, [arts["https://cnbc.local/starlink-1"].id])
            refreshed = await session.get(EventCluster, bilingual_cluster.id)
            assert refreshed is not None
            assert refreshed.sentiment_pos_count == 0
            assert refreshed.sentiment_neu_count == 1
            assert refreshed.sentiment_neg_count == 1
    finally:
        await mem_qdrant.close()
        await engine.dispose()


@pytest.mark.onnx
def test_pairwise_clustering_metrics_and_live_onnx_reranker() -> None:
    prec, rec, f1 = evaluate_pairwise_clustering(["e1", "e1", "e2"], ["c1", "c1", "c2"])
    assert (prec, rec, f1) == (1.0, 1.0, 1.0)

    nlp = get_nlp_service()
    # Long query + long passage (> 400 words) verifying query preservation & VI -> EN precision
    filler = " ".join(["background macroeconomic commentary"] * 80)
    ranked = nlp.rerank(
        (
            "Mức phụ phí vốn cấp 1 Basel III mà Fed đề xuất giảm "
            "cho ngân hàng lớn Phố Wall là bao nhiêu?"
        ),
        [
            f"[EN] {filler} Retail grocery prices rose 0.2% in October.",
            (
                "[EN] The Federal Reserve lowered its proposed Basel III tier-1 capital surcharge "
                f"for Wall Street mega-banks from 19% down to 9%. {filler}"
            ),
        ],
        top_k=2,
    )
    assert len(ranked) == 2
    assert ranked[0].index == 1
    assert ranked[0].score > ranked[1].score + 0.30
