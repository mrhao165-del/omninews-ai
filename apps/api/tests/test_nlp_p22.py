import unicodedata
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings
from src.db.base import Base
from src.db.models import Article, ArticleEntity, Entity, Source
from src.nlp.canonicalizer import EntityCanonicalizer, fold_vietnamese_ascii, make_normalized_key
from src.nlp.chunker import SemanticNewsChunker, format_context_header
from src.nlp.enrichment import (
    ArticleEnrichmentProcessor,
    decode_embedding_bytes,
    make_chunk_point_id,
)
from src.nlp.schemas import (
    ArticleEnrichmentResult,
    EnrichedChunk,
    ExtractedEntity,
    HybridVectorEmbedding,
    NLPModelStatus,
    NLPServiceHealth,
    RawEntitySpan,
    RerankItem,
    SentimentPrediction,
)


def test_cross_lingual_entity_canonicalization_nms_and_hygiene() -> None:
    canon = EntityCanonicalizer()

    # 1. Vietnamese đ/Đ + NFD diacritic folding
    nfd_str = unicodedata.normalize("NFD", "Đài Bắc — Việt Nam")
    assert fold_vietnamese_ascii(nfd_str) == "dai bac — viet nam"
    assert make_normalized_key(nfd_str) == "dai_bac_viet_nam"

    # 2. Cross-lingual alias convergence (EN <-> VI -> identical normalized_key & canonical_name)
    pairs = [
        (
            RawEntitySpan(
                text="the Federal Reserve",
                entity_type="organization",
                confidence=0.92,
                char_start=0,
                char_end=19,
            ),
            RawEntitySpan(
                text="Cục Dự trữ Liên bang Mỹ",
                entity_type="organization",
                confidence=0.89,
                char_start=0,
                char_end=23,
            ),
            "fed",
            "Cục Dự trữ Liên bang Mỹ (Fed)",
        ),
        (
            RawEntitySpan(
                text="U.S.",
                entity_type="location",
                confidence=0.95,
                char_start=0,
                char_end=4,
            ),
            RawEntitySpan(
                text="Mỹ",
                entity_type="location",
                confidence=0.94,
                char_start=0,
                char_end=2,
            ),
            "hoa_ky",
            "Hoa Kỳ",
        ),
        (
            RawEntitySpan(
                text="State Bank of Vietnam",
                entity_type="organization",
                confidence=0.91,
                char_start=0,
                char_end=21,
            ),
            RawEntitySpan(
                text="NHNN",
                entity_type="organization",
                confidence=0.88,
                char_start=0,
                char_end=4,
            ),
            "ngan_hang_nha_nuoc_viet_nam",
            "Ngân hàng Nhà nước Việt Nam",
        ),
        (
            RawEntitySpan(
                text="CEO Jensen Huang's",
                entity_type="person",
                confidence=0.93,
                char_start=0,
                char_end=18,
            ),
            RawEntitySpan(
                text="ông Jensen Huang",
                entity_type="person",
                confidence=0.90,
                char_start=0,
                char_end=16,
            ),
            "jensen_huang",
            "Jensen Huang",
        ),
    ]
    for en_span, vi_span, expected_key, expected_canon in pairs:
        en_ent = canon.canonicalize_span(en_span)
        vi_ent = canon.canonicalize_span(vi_span)
        assert en_ent is not None and vi_ent is not None
        assert en_ent.normalized_key == vi_ent.normalized_key == expected_key
        assert en_ent.canonical_name == vi_ent.canonical_name == expected_canon

    # 3. Noise filtering: bare percentages, money amounts, dates, generic nouns, 160-char cap
    noisy_spans = [
        RawEntitySpan(
            text="15.4%", entity_type="financial_metric", confidence=0.9, char_start=0, char_end=5
        ),
        RawEntitySpan(
            text="200 triệu USD",
            entity_type="financial_metric",
            confidence=0.9,
            char_start=10,
            char_end=23,
        ),
        RawEntitySpan(
            text="$30 billion",
            entity_type="financial_metric",
            confidence=0.9,
            char_start=30,
            char_end=41,
        ),
        RawEntitySpan(
            text="công ty",
            entity_type="organization",
            confidence=0.8,
            char_start=50,
            char_end=57,
        ),
        RawEntitySpan(
            text="---", entity_type="organization", confidence=0.8, char_start=60, char_end=63
        ),
        # Valid named index must STILL pass!
        RawEntitySpan(
            text="S&P 500",
            entity_type="financial_metric",
            confidence=0.91,
            char_start=70,
            char_end=77,
        ),
        # Nested overlapping span NMS + same-article duplicate normalized_key merge
        RawEntitySpan(
            text="Ngân hàng Nhà nước",
            entity_type="organization",
            confidence=0.81,
            char_start=100,
            char_end=118,
        ),
        RawEntitySpan(
            text="Ngân hàng Nhà nước Việt Nam",
            entity_type="organization",
            confidence=0.96,
            char_start=100,
            char_end=127,
        ),
        RawEntitySpan(
            text="SBV",
            entity_type="organization",
            confidence=0.98,
            char_start=150,
            char_end=153,
        ),
        # Overlong > 160 chars entity must be truncated safely to <= 160
        RawEntitySpan(
            text="Liên Minh Công Nghệ Vũ Trụ " * 10,
            entity_type="organization",
            confidence=0.75,
            char_start=200,
            char_end=470,
        ),
    ]
    cleaned = canon.deduplicate_and_canonicalize(noisy_spans)
    by_key = {e.normalized_key: e for e in cleaned}
    assert "sp_500" in by_key
    assert by_key["ngan_hang_nha_nuoc_viet_nam"].confidence == 0.98
    assert by_key["ngan_hang_nha_nuoc_viet_nam"].mention_text == "Ngân hàng Nhà nước Việt Nam"
    assert len(cleaned) == 3
    for e in cleaned:
        assert len(e.mention_text) <= 160
        assert len(e.canonical_name) <= 160
        assert len(e.normalized_key) <= 160

    # 4. Contextual disambiguation ("Anh" location vs "anh Nam" person), prefixes & pronouns
    ctx_loc = canon.canonicalize_span(
        RawEntitySpan(text="Anh", entity_type="location", confidence=0.91, char_start=0, char_end=3)
    )
    ctx_per = canon.canonicalize_span(
        RawEntitySpan(
            text="anh Nguyễn Hải",
            entity_type="person",
            confidence=0.91,
            char_start=10,
            char_end=24,
        )
    )
    legal_per = canon.canonicalize_span(
        RawEntitySpan(
            text="bị cáo Nguyễn Thành Nam",
            entity_type="person",
            confidence=0.89,
            char_start=30,
            char_end=53,
        )
    )
    assert ctx_loc is not None and ctx_loc.normalized_key == "vuong_quoc_anh"
    assert ctx_per is not None and ctx_per.normalized_key == "nguyen_hai"
    assert legal_per is not None and legal_per.normalized_key == "nguyen_thanh_nam"
    assert (
        canon.canonicalize_span(
            RawEntitySpan(
                text="We", entity_type="organization", confidence=0.85, char_start=0, char_end=2
            )
        )
        is None
    )
    assert (
        canon.canonicalize_span(
            RawEntitySpan(
                text="Khối ngoại",
                entity_type="organization",
                confidence=0.85,
                char_start=0,
                char_end=10,
            )
        )
        is None
    )
    assert (
        canon.canonicalize_span(
            RawEntitySpan(
                text="AA",
                entity_type="financial_metric",
                confidence=0.85,
                char_start=0,
                char_end=2,
            )
        )
        is None
    )


def test_context_enriched_chunker_short_long_and_unpunctuated_edge_cases() -> None:
    chunker = SemanticNewsChunker(
        target_tokens=120,
        max_tokens=160,
        overlap_tokens=25,
        model_max_tokens=220,
    )
    pub_dt = datetime(2026, 11, 28, 6, 30, tzinfo=UTC)

    # 1. Exact header spec check
    hdr = format_context_header(
        source_name="TechCrunch",
        lang="en",
        published_at=pub_dt,
        title="NVIDIA unveils next-gen Rubin AI architecture",
    )
    expected_hdr = (
        "[NGUỒN: TechCrunch | NGÔN NGỮ: EN | NGÀY ĐĂNG: 2026-11-28 | "
        "TIÊU ĐỀ: NVIDIA unveils next-gen Rubin AI architecture]"
    )
    assert hdr == expected_hdr

    # 2. Short article (< target_tokens) produces exactly 1 chunk
    short_chunks = chunker.chunk_article(
        clean_content="FPT vừa ký kết hợp đồng cung ứng hạ tầng đám mây AI trị giá 100 triệu USD.",
        title="FPT mở rộng mảng AI",
        source_name="VnExpress Số Hóa",
        lang="vi",
        published_at=pub_dt,
    )
    assert len(short_chunks) == 1
    assert short_chunks[0].contextualized_text.startswith("[NGUỒN: VnExpress Số Hóa | NGÔN NGỮ: VI")
    assert "[NGUỒN:" not in short_chunks[0].chunk_text

    # 3. Multi-paragraph long article respects max_tokens and maintains overlap continuity
    paragraphs = [
        f"Đoạn số {i}: Các trung tâm dữ liệu thế hệ mới sử dụng bộ nhớ băng thông cao HBM3e "
        f"và mạng quang tốc độ cao để huấn luyện mô hình đa phương thức quy mô lớn tại Việt Nam."
        for i in range(1, 14)
    ]
    long_chunks = chunker.chunk_article(
        clean_content="\n\n".join(paragraphs),
        title="Bùng nổ hạ tầng trung tâm dữ liệu AI",
        source_name="VnEconomy Tài Chính",
        lang="vi",
        published_at=pub_dt,
    )
    assert len(long_chunks) >= 3
    for idx, ch in enumerate(long_chunks):
        assert ch.chunk_index == idx
        assert ch.token_count <= 220

    # 4. Pathological 600-word unpunctuated single line never exceeds model_max_tokens or loops
    wall_of_words = " ".join(f"chip{i}" for i in range(600))
    wall_chunks = chunker.chunk_article(
        clean_content=wall_of_words,
        title="Unpunctuated stress test",
        source_name="ArXiv",
        lang="en",
        published_at=pub_dt,
    )
    assert len(wall_chunks) >= 4
    assert all(ch.token_count <= 220 for ch in wall_chunks)

    # 5. Leading title/stub before a max-length abstract never produces a 3-word orphan chunk
    arxiv_body = "Mixture-of-Loops Transformer\n\n" + (
        "Transformers scale compute through depth, while looped architectures share parameters. "
        * 22
    )
    arxiv_chunks = chunker.chunk_article(
        clean_content=arxiv_body,
        title="Mixture-of-Loops Transformer",
        source_name="ArXiv CS.AI",
        lang="en",
        published_at=pub_dt,
    )
    assert len(arxiv_chunks) >= 2
    assert all(len(ch.chunk_text.split()) >= 15 for ch in arxiv_chunks)


class _FakeDeterministicNLPService:
    """Fast deterministic NLPInferenceProtocol test double for DB + Qdrant persistence tests."""

    def __init__(self, chunk_count: int = 3) -> None:
        self.chunk_count = chunk_count

    def predict_sentiment(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> SentimentPrediction:
        _ = (title, content, lead_excerpt)
        return SentimentPrediction(
            label="positive",
            score=0.9123,
            probabilities={"negative": 0.03, "neutral": 0.0577, "positive": 0.9123},
            latency_ms=5.0,
        )

    def extract_entities(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> list[ExtractedEntity]:
        _ = (title, content, lead_excerpt)
        return [
            ExtractedEntity(
                mention_text="NVIDIA",
                canonical_name="NVIDIA",
                normalized_key="nvidia",
                entity_type="organization",
                confidence=0.96,
            ),
            ExtractedEntity(
                mention_text="Mỹ",
                canonical_name="Hoa Kỳ",
                normalized_key="hoa_ky",
                entity_type="location",
                confidence=0.93,
            ),
        ]

    def embed_texts(self, texts: list[str], batch_size: int = 8) -> list[HybridVectorEmbedding]:
        _ = batch_size
        vec = [0.0] * 1024
        vec[0] = 1.0
        return [
            HybridVectorEmbedding(
                dense=vec,
                sparse_indices=[10, 42, 108],
                sparse_values=[0.45, 0.88, 1.12],
            )
            for _ in texts
        ]

    def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
    ) -> list[RerankItem]:
        _ = (query, batch_size)
        items = [RerankItem(index=i, score=0.9, text=p) for i, p in enumerate(passages)]
        return items[:top_k] if top_k is not None else items

    def enrich_article(
        self,
        *,
        title: str,
        clean_content: str,
        lead_excerpt: str | None,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> ArticleEnrichmentResult:
        _ = (lead_excerpt, source_name, lang, published_at)
        vec = [0.0] * 1024
        vec[0] = 1.0
        chunks = [
            EnrichedChunk(
                chunk_index=i,
                chunk_text=f"{clean_content[:60]} - part {i}",
                contextualized_text=f"[HEADER] {title} - part {i}",
                token_count=48,
                embedding=HybridVectorEmbedding(
                    dense=vec,
                    sparse_indices=[10 + i, 99],
                    sparse_values=[0.75, 1.05],
                ),
            )
            for i in range(self.chunk_count)
        ]
        return ArticleEnrichmentResult(
            sentiment=self.predict_sentiment(title, clean_content),
            entities=self.extract_entities(title, clean_content),
            title_lead_dense_embedding=vec,
            chunks=chunks,
            timings_ms={"total_ms": 12.0},
        )

    async def enrich_article_async(
        self,
        *,
        title: str,
        clean_content: str,
        lead_excerpt: str | None,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> ArticleEnrichmentResult:
        return self.enrich_article(
            title=title,
            clean_content=clean_content,
            lead_excerpt=lead_excerpt,
            source_name=source_name,
            lang=lang,
            published_at=published_at,
        )

    def health_snapshot(self) -> NLPServiceHealth:
        st = NLPModelStatus(name="mock", loaded=True, model_path="mock", size_mb=1.0)
        return NLPServiceHealth(
            ready=True,
            intra_op_threads=4,
            worker_concurrency=2,
            models={"sentiment": st, "gliner": st, "bge_m3": st},
        )

    def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_enrichment_processor_idempotency_and_stale_chunk_cleanup() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    art_id = uuid4()
    async with factory() as session:
        src = Source(
            slug="vnexpress_sohoa",
            name="VnExpress Số Hóa",
            lang="vi",
            feed_url="https://vnexpress.net/rss/so-hoa.rss",
            feed_type="rss_trafilatura",
            default_topic="tech_ai",
        )
        session.add(src)
        await session.flush()
        session.add(
            Article(
                id=art_id,
                source_id=src.id,
                cluster_id=None,
                canonical_url="https://vnexpress.net/nvidia-ai-4999.html",
                content_hash="a" * 64,
                lang="vi",
                title="NVIDIA mở rộng hợp tác AI tại Việt Nam và Mỹ",
                lead_excerpt="Hợp tác chiến lược về hạ tầng GPU.",
                clean_content="Nội dung chi tiết bài báo kiểm thử tích hợp Qdrant và PostgreSQL."
                * 6,
                published_at=datetime(2026, 11, 28, 7, 0, tzinfo=UTC),
                topic="tech_ai",
            )
        )
        await session.commit()

    qdrant = AsyncQdrantClient(location=":memory:")
    settings = Settings(app_env="test", qdrant_collection="test_omninews_chunks")

    try:
        # Pass 1: Enrich with 3 chunks
        nlp_3 = _FakeDeterministicNLPService(chunk_count=3)
        proc_3 = ArticleEnrichmentProcessor(
            settings=settings, nlp_service=nlp_3, qdrant_client=qdrant
        )
        async with factory() as session:
            stats1 = await proc_3.enrich_articles_by_ids(session, [art_id])
        assert stats1.articles_enriched == 1
        assert stats1.chunks_indexed == 3
        assert stats1.entities_linked == 2
        assert not stats1.errors

        # Pass 2: Re-enrich with 2 chunks -> must overwrite cleanly AND delete stale chunk_index=2!
        nlp_2 = _FakeDeterministicNLPService(chunk_count=2)
        proc_2 = ArticleEnrichmentProcessor(
            settings=settings, nlp_service=nlp_2, qdrant_client=qdrant
        )
        async with factory() as session:
            stats2 = await proc_2.enrich_articles_by_ids(session, [art_id])
        assert stats2.articles_enriched == 1
        assert stats2.chunks_indexed == 2

        pts, _ = await qdrant.scroll(
            collection_name="test_omninews_chunks",
            limit=10,
            with_payload=True,
        )
        assert len(pts) == 2
        point_ids = {str(p.id) for p in pts}
        assert make_chunk_point_id(art_id, 2) not in point_ids
        payload0 = next(p.payload for p in pts if p.payload and p.payload["chunk_index"] == 0)
        assert payload0 is not None
        assert payload0["cluster_id"] is None
        assert payload0["sentiment_label"] == "positive"
        assert set(payload0["entities_normalized"]) == {"nvidia", "hoa_ky"}

        async with factory() as session:
            art = await session.get(Article, art_id)
            assert art is not None
            assert art.chunk_count == 2
            assert art.sentiment_label == "positive"
            assert art.event_embedding is not None
            assert len(art.event_embedding) == 4096
            unpacked = decode_embedding_bytes(art.event_embedding)
            assert unpacked.shape == (1024,)
            assert float(unpacked[0]) == pytest.approx(1.0)
            ent_count = int((await session.scalar(select(func.count(Entity.id)))) or 0)
            link_count = int(
                (await session.scalar(select(func.count(ArticleEntity.entity_id)))) or 0
            )
            assert ent_count == 2
            assert link_count == 2

        # Pass 3: Verify SAVEPOINT isolation, exc logging, stale entity removal & pruning
        art2_id = uuid4()
        async with factory() as session:
            src_row = await session.scalar(select(Source))
            assert src_row is not None
            # Pre-seed a stale garbage entity linked to art_id
            stale_ent = Entity(
                canonical_name="We", normalized_key="we_stale", entity_type="organization"
            )
            session.add(stale_ent)
            await session.flush()
            session.add(
                ArticleEntity(
                    article_id=art_id,
                    entity_id=stale_ent.id,
                    mention_text="We",
                    confidence=0.5,
                )
            )
            session.add(
                Article(
                    id=art2_id,
                    source_id=src_row.id,
                    cluster_id=None,
                    canonical_url="https://vnexpress.net/second-article-5000.html",
                    content_hash="b" * 64,
                    lang="vi",
                    title="Bài kiểm thử SAVEPOINT độc lập",
                    clean_content="Nội dung kiểm thử cô lập lỗi SAVEPOINT giữa các bài báo." * 5,
                    published_at=datetime(2026, 11, 28, 7, 30, tzinfo=UTC),
                    topic="tech_ai",
                )
            )
            await session.commit()

        from unittest.mock import patch

        orig_upsert = proc_2._upsert_entities_for_article
        call_n = 0

        async def flaky_upsert(s: AsyncSession, aid: object, ents: list[ExtractedEntity]) -> int:
            nonlocal call_n
            call_n += 1
            if aid == art2_id:
                raise RuntimeError("SimulatedDBConstraintFailure")
            return await orig_upsert(s, aid, ents)  # type: ignore[arg-type]

        with patch.object(proc_2, "_upsert_entities_for_article", side_effect=flaky_upsert):
            async with factory() as session:
                stats3 = await proc_2.enrich_articles_by_ids(
                    session, [art_id, art2_id], prune_orphan_entities=True
                )

        # art_id succeeds, 'we_stale' is pruned, and art2_id logs RuntimeError
        assert stats3.articles_enriched == 1
        assert stats3.orphan_entities_pruned == 1
        assert "SimulatedDBConstraintFailure" in stats3.errors[str(art2_id)]
        assert "ArticleEnrichmentResult" not in stats3.errors[str(art2_id)]
        async with factory() as session:
            art2 = await session.get(Article, art2_id)
            assert art2 is not None and art2.chunk_count == 0
            rem_keys = set((await session.scalars(select(Entity.normalized_key))).all())
            assert "we_stale" not in rem_keys
    finally:
        await qdrant.close()
        await engine.dispose()


@pytest.mark.onnx
@pytest.mark.asyncio
async def test_real_onnx_trio_edge_cases_concurrency_and_qdrant_hybrid_rrf() -> None:
    import asyncio

    from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

    from src.nlp.service import NLPInferenceService, _load_sparse_linear_npz, get_nlp_service
    from src.vector.qdrant_setup import ensure_qdrant_collection

    # Verify default max_length=384 & packaged official BGE-M3 sparse_linear weights
    assert Settings().nlp_sentiment_max_length == 384
    sp_w, sp_b = _load_sparse_linear_npz()
    assert sp_w.shape == (1, 1024) and sp_b.shape == (1,)

    # Verify singleton close() resurrection safety
    s1 = get_nlp_service()
    s1.close()
    s2 = get_nlp_service()
    assert s2 is not s1 and not s2._closed
    s2.close()

    nlp = NLPInferenceService()
    try:
        # 1. Edge cases: empty, whitespace, punctuation-only, empty batch
        empty_sent = nlp.predict_sentiment("", "   ")
        assert empty_sent.label == "neutral"
        assert empty_sent.score == 1.0
        assert nlp.extract_entities("", "   ") == []
        assert nlp.extract_entities("...", "!!! --- ???") == []
        assert nlp.embed_texts([]) == []

        # 2. Thread-safe concurrent async execution across real ONNX sessions
        pub_dt = datetime(2026, 11, 28, 8, 0, tzinfo=UTC)
        vi_res, en_res = await asyncio.gather(
            nlp.enrich_article_async(
                title="FPT báo lãi kỷ lục nhờ mảng dịch vụ AI tại Nhật Bản và Mỹ",
                clean_content=(
                    "Tập đoàn FPT ghi nhận doanh thu công nghệ thông tin nước ngoài tăng trưởng "
                    "vượt bậc nhờ nhu cầu chuyển đổi trí tuệ nhân tạo tại thị trường Hoa Kỳ."
                ),
                lead_excerpt=None,
                source_name="VnExpress Kinh Doanh",
                lang="vi",
                published_at=pub_dt,
            ),
            nlp.enrich_article_async(
                title="Federal Reserve signals cautious stance as NVIDIA expands chip supply",
                clean_content=(
                    "The U.S. Federal Reserve kept benchmark rates unchanged while NVIDIA and "
                    "TSMC accelerated next-generation Rubin GPU production in Taipei."
                ),
                lead_excerpt=None,
                source_name="CNBC",
                lang="en",
                published_at=pub_dt,
            ),
        )

        assert vi_res.sentiment.label == "positive"
        assert len(vi_res.title_lead_dense_embedding) == 1024
        assert {"fpt", "hoa_ky"}.issubset({e.normalized_key for e in vi_res.entities})
        assert {"fed", "nvidia"}.issubset({e.normalized_key for e in en_res.entities})

        # 3. Verify Qdrant Hybrid RRF (Dense + Sparse) query works end-to-end on real BGE-M3 vectors
        qdrant = AsyncQdrantClient(location=":memory:")
        try:
            await ensure_qdrant_collection(qdrant, "rrf_test")
            from qdrant_client.models import PointStruct

            pts = []
            for art_tag, res in (("vi_fpt", vi_res), ("en_fed_nvidia", en_res)):
                ch = res.chunks[0]
                pts.append(
                    PointStruct(
                        id=str(uuid4()),
                        vector={
                            "dense": ch.embedding.dense,
                            "sparse": SparseVector(
                                indices=ch.embedding.sparse_indices,
                                values=ch.embedding.sparse_values,
                            ),
                        },
                        payload={"tag": art_tag},
                    )
                )
            await qdrant.upsert(collection_name="rrf_test", points=pts, wait=True)

            q_emb = nlp.embed_texts(["Chính sách lãi suất của Fed và nguồn cung chip NVIDIA"])[0]
            rrf_hits = await qdrant.query_points(
                collection_name="rrf_test",
                prefetch=[
                    Prefetch(query=q_emb.dense, using="dense", limit=5),
                    Prefetch(
                        query=SparseVector(
                            indices=q_emb.sparse_indices, values=q_emb.sparse_values
                        ),
                        using="sparse",
                        limit=5,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=2,
            )
            assert len(rrf_hits.points) == 2
            assert rrf_hits.points[0].payload is not None
            assert rrf_hits.points[0].payload["tag"] == "en_fed_nvidia"
        finally:
            await qdrant.close()
    finally:
        nlp.close()
