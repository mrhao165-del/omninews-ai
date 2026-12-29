"""Unit & archive lifecycle tests for v2-single-source-01 calibration (Spec 10 Section 3 & 5.3)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from src.core.config import Settings
from src.db.models import Article, EventCluster, Source
from src.db.models import ArticleRetentionDecision as Row
from src.nlp.enrichment import encode_embedding_bytes
from src.retention.archive import score_articles
from src.retention.scoring import Candidate, score_cluster, score_cluster_detailed
from src.retention.single_source_v2 import (
    V2_DEFAULT_POLICY_VERSION,
    analyze_single_source_evidence,
    compute_policy_config_hash,
    extract_canonical_material_numbers,
)
from tests.test_weekly_retention_acceptance import _make_mem_db, _unit_vec

START = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)


def _v2_settings(**overrides: object) -> Settings:
    params: dict[str, object] = {
        "_env_file": None,
        "app_env": "test",
        "news_retention_policy_version": V2_DEFAULT_POLICY_VERSION,
        "news_importance_scoring_enabled": True,
        "news_intelligent_retention_enabled": True,
    }
    params.update(overrides)
    return Settings(**params)  # type: ignore[arg-type]


def _cand(
    idx: int,
    *,
    lang: str = "vi",
    slug: str = "vnexpress_sohoa",
    title: str = "Tiêu đề bài báo",
    lead: str | None = "Mở đầu ngắn gọn.",
    content: str = "Nội dung kiểm thử cơ bản.",
    vec_seed: int | None = None,
    clustering_verified: bool = True,
    cluster_id: UUID | None = None,
    locked_tier: str | None = None,
    simhash: int | None = None,
    entities: frozenset[str] = frozenset(),
) -> Candidate:
    vec = _unit_vec(vec_seed if vec_seed is not None else idx + 10)
    return Candidate(
        id=UUID(int=idx + 1),
        published_at=START + timedelta(hours=idx),
        lang=lang,
        source_slug=slug,
        title=title,
        lead_excerpt=lead,
        clean_content=content,
        event_embedding=encode_embedding_bytes(vec),
        entities=entities,
        relevant_entities=entities,
        simhash=simhash,
        locked_tier=locked_tier,
        cluster_id=cluster_id or UUID(int=9000),
        clustering_verified=clustering_verified,
    )


def test_v2_examples_interview_14d_report_30d_and_price_table_7d() -> None:
    """Verify exact Section 3.3 calibration examples across VI and EN."""
    cfg = _v2_settings()

    # Example 1 (VI): Interview with named role (E1=25) + 2 facts (E2=20) + 1 explanation (E3=10)
    # + named document anchor (E4=10) => S=65 -> 14 days (important)
    interview_vi = _cand(
        1,
        title="Phỏng vấn lãnh đạo ngành bán dẫn về chuỗi cung ứng chip 2026",
        content=(
            "Ông Nguyễn Minh Quân, Giám đốc kỹ thuật Tập đoàn FPT Semiconductor, cho biết "
            "nhu cầu kỹ sư đóng gói chip tăng 35% với mức đầu tư đạt 420 triệu USD cho "
            "dây chuyền đóng gói phiên bản v2.0.\n\n"
            "Nguyên nhân cốt lõi là do các nhà máy khu vực mở rộng dây chuyền kiểm thử khiến "
            "áp lực tuyển dụng nhân lực bán dẫn trình độ cao gia tăng mạnh trong hai năm tới."
        ),
    )
    dec_map, diag_map = score_cluster_detailed([interview_vi], cfg)
    d1 = dec_map[interview_vi.id]
    assert d1.importance_score == 65
    assert d1.retention_tier == "important"
    assert d1.retain_until == interview_vi.published_at + timedelta(days=14)
    assert sum(d1.score_breakdown.values()) == 65
    assert diag_map[interview_vi.id]["winning_scale"] == "single_source_s"
    assert diag_map[interview_vi.id]["v1_score"] <= 40

    # Example 2 (VI): Primary report + methodology (E1=40) + 2 facts (E2=20) + 2-para depth (E3=20)
    # + effective date anchor & separate-sentence scope (E4=20 or 10) => S >= 90 -> 30d (high_value)
    report_vi = _cand(
        2,
        title="Báo cáo hạ tầng trung tâm dữ liệu xanh tại Việt Nam năm 2026",
        content=(
            "Báo cáo của Ngân hàng Thế giới công bố quý IV/2026 dựa trên khảo sát trên 1.200 "
            "doanh nghiệp hạ tầng số cho thấy công suất điện toán tăng 48% lên 2,4 tỷ USD "
            "cùng Quyết định 411/2026/QĐ-TTg có hiệu lực từ ngày 01/07/2026.\n\n"
            "Nguyên nhân chính là do quy hoạch nguồn điện sạch được rút ngắn thủ tục dẫn đến "
            "dòng vốn quốc tế đổ mạnh vào các cụm máy chủ AI tại miền Nam.\n\n"
            "So với giai đoạn 2022–2024, hiệu suất sử dụng năng lượng cao hơn 22% nhờ mô hình "
            "làm mát lỏng thế hệ mới. Quy định áp dụng đối với toàn bộ trung tâm dữ liệu trên 5 MW."
        ),
    )
    d2 = score_cluster([report_vi], cfg)[report_vi.id]
    assert d2.importance_score is not None and d2.importance_score >= 90
    assert d2.retention_tier == "high_value"
    assert d2.retain_until == report_vi.published_at + timedelta(days=30)

    # Example 3 (EN): Primary research study + methodology + 2-para depth -> 30d (high_value)
    report_en = _cand(
        3,
        lang="en",
        slug="arxiv_cs_ai",
        title="Empirical evaluation of bilingual retrieval models arXiv:2612.04123",
        content=(
            "A technical report published by Stanford HAI covering a dataset of 14,500 articles "
            "in arXiv:2612.04123 found that hybrid retrieval improved accuracy by 19% while "
            "reducing latency by 42% compared to baseline systems.\n\n"
            "The experimental framework evaluates cross-lingual dense and sparse vectors across "
            "low-resource domains using controlled negative sampling.\n\n"
            "Compared with single-language dense indexes, the hybrid pipeline achieves higher "
            "precision while exposing a structural trade-off between memory footprint and recall. "
            "The evaluation protocol applies to all multilingual enterprise search deployments."
        ),
    )
    d3 = score_cluster([report_en], cfg)[report_en.id]
    assert d3.retention_tier == "high_value"
    assert d3.retain_until == report_en.published_at + timedelta(days=30)

    # Example 4: Data-backed deep analysis without quote (E1=0, E2=20, E3=20, E4=20 -> 60 -> 14d)
    analysis_no_quote = _cand(
        4,
        title="Phân tích cấu trúc tín dụng xanh theo kiến trúc chuẩn hóa v2.1",
        content=(
            "Dư nợ tín dụng xanh toàn thị trường tăng 18,5% đạt 650 nghìn tỷ đồng trong năm 2026 "
            "theo tiêu chuẩn phân loại phiên bản v2.1.\n\n"
            "Nguyên nhân cốt lõi là do chênh lệch chi phí vốn ưu đãi dẫn đến nhiều ngân hàng "
            "thương mại tái cơ cấu danh mục cho vay trung và dài hạn.\n\n"
            "So với mặt bằng năm 2023, tỷ lệ nợ xấu nhóm dự án năng lượng tái tạo thấp hơn 1,4% "
            "và hệ quả trực tiếp đối với các doanh nghiệp xuất khẩu là điều kiện tuân thủ mới."
        ),
    )
    d4 = score_cluster([analysis_no_quote], cfg)[analysis_no_quote.id]
    assert d4.score_breakdown["e1_primary_source"] == 0
    assert d4.score_breakdown["e2_concrete_facts"] == 20
    assert d4.score_breakdown["e3_analytical_depth"] == 20
    assert d4.importance_score == 60
    assert d4.retention_tier == "important"

    # Example 5: Long price table with many numbers but NO analysis/primary source -> 7d (standard)
    price_table = _cand(
        5,
        title="Giá vàng hôm nay 28/12/2026: Bảng giá vàng SJC và tỷ giá ngoại tệ ngày mới",
        content="\n".join(
            [
                f"Giá vàng SJC khu vực {i}: mua vào {80 + i}.5 triệu đồng, "
                f"bán ra {82 + i}.5 triệu đồng."
                for i in range(1, 20)
            ]
        ),
    )
    d5 = score_cluster([price_table], cfg)[price_table.id]
    assert d5.retention_tier == "standard"
    assert d5.retain_until == price_table.published_at + timedelta(days=7)


def test_v2_promotional_conflict_repeated_sentences_and_unclustered_guard() -> None:
    cfg = _v2_settings()

    # Promotional + strong primary evidence -> pending_review conflict!
    promo_conflict = _cand(
        1,
        title="Thông cáo báo chí: Báo cáo của Stanford công bố kết quả kiểm định AI",
        content=(
            "Báo cáo của Stanford công bố khảo sát trên 500 doanh nghiệp theo Nghị định "
            "13/2023/NĐ-CP ghi nhận doanh thu tăng 25% lên 120 triệu USD. "
            "Liên hệ hotline nhận ưu đãi giảm giá."
        ),
    )
    d_conf = score_cluster([promo_conflict], cfg)[promo_conflict.id]
    assert d_conf.retention_tier == "pending_review"
    assert d_conf.importance_score is None
    assert "promotional_evidence_conflict" in d_conf.decision_reasons

    # Repeated identical sentences MUST NOT double-count E1 or E2!
    repeated_sent = "Ông Lê Văn An, Giám đốc khối công nghệ, cho biết tỷ lệ nội địa hóa đạt 12%."
    ev = analyze_single_source_evidence(
        title="Ghi nhận ngắn",
        lead_excerpt=None,
        clean_content=f"{repeated_sent}\n\n{repeated_sent}\n\n{repeated_sent}",
        lang="vi",
        settings=cfg,
    )
    assert ev.e1_primary_source == 25  # NOT 40!
    assert ev.e2_concrete_facts == 10  # NOT 20!

    # Unclustered / incomplete NLP article -> pending_review under v2
    unclustered = _cand(2, clustering_verified=False, cluster_id=None)
    d_uncl = score_cluster([unclustered], cfg)[unclustered.id]
    assert d_uncl.retention_tier == "pending_review"
    assert d_uncl.decision_reasons == ["unclustered_or_incomplete_nlp"]


def test_v2_same_publisher_sections_repost_guard_and_canonical_near_copy() -> None:
    cfg = _v2_settings()

    # Canonical number normalization strips update timestamps, page numbers, ad codes & 1,000/1.000
    n1 = extract_canonical_material_numbers(
        "Cập nhật 14:30 28/12/2026 Trang 1/3",
        "Mã QC: 99123",
        "Doanh thu đạt 1,000 tỷ đồng ngày 28/12/2026.",
    )
    n2 = extract_canonical_material_numbers(
        "Cập nhật 16:45 28/12/2026 Trang 2/3",
        "Mã QC: 55412",
        "Doanh thu đạt 1.000 tỷ đồng ngày 2026-12-28.",
    )
    assert n1 == n2

    # Same-newspaper sections merge into 1 publisher; repost attributed to Reuters is blocked
    repost = _cand(
        1,
        slug="vnexpress_sohoa",
        title="Theo Reuters: Báo cáo mới về thị trường bán dẫn toàn cầu",
        content=(
            "Theo Reuters, báo cáo của Gartner công bố khảo sát trên 800 doanh nghiệp cho thấy "
            "chi tiêu chip AI tăng 40% đạt 85 tỷ USD."
        ),
    )
    d_rep = score_cluster([repost], cfg)[repost.id]
    assert d_rep.retention_tier == "standard"
    assert any(r.startswith("repost_blocked:reuters") for r in d_rep.decision_reasons)

    # Near-copy (cosine >= 0.97) with only page/timestamp/number-format changes -> near_duplicate!
    rich_body_a = (
        "Ông Nguyễn Minh Quân, Giám đốc kỹ thuật FPT, cho biết đầu tư đạt 1,000 triệu USD "
        "với tốc độ tăng 25% theo Nghị định 13/2023/NĐ-CP. Cập nhật 08:15 Trang 1/2.\n\n"
        "Nguyên nhân chính là do nhu cầu trung tâm dữ liệu tăng vọt dẫn đến mở rộng công suất."
    )
    rich_body_b = (
        "Ông Nguyễn Minh Quân, Giám đốc kỹ thuật FPT, cho biết đầu tư đạt 1.000 triệu USD "
        "với tốc độ tăng 25% theo Nghị định 13/2023/NĐ-CP. "
        "Cập nhật 11:45 Trang 2/2 Mã QC: 8821.\n\n"
        "Nguyên nhân chính là do nhu cầu trung tâm dữ liệu tăng vọt dẫn đến mở rộng công suất."
    )
    a1 = _cand(1, slug="vnexpress_sohoa", content=rich_body_a, vec_seed=77)
    a2 = _cand(2, slug="vnexpress_kinhdoanh", content=rich_body_b, vec_seed=77)
    res = score_cluster([a1, a2], cfg)
    assert res[a1.id].retention_tier == "high_value"
    assert res[a2.id].retention_tier == "standard"
    assert "near_duplicate" in res[a2.id].decision_reasons

    # Deterministic config hash changes when single-source thresholds change
    h1 = compute_policy_config_hash(_v2_settings(news_single_source_important_threshold=60))
    h2 = compute_policy_config_hash(_v2_settings(news_single_source_important_threshold=65))
    assert h1 != h2


@pytest.mark.asyncio
async def test_v2_version_switch_blocks_shortening_active_protection() -> None:
    """Section 3.2.5: Switching policy version must NEVER shorten an active protected deadline."""
    engine, sf = await _make_mem_db()
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    pub = now - timedelta(days=10)
    art_id = uuid4()
    cid = uuid4()
    try:
        async with sf.begin() as s:
            src = Source(
                id=1,
                slug="vnexpress_sohoa",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.test/rss",
                default_topic="tech_ai",
            )
            cl = EventCluster(
                id=cid,
                canonical_title_vi="Cụm bảo vệ",
                primary_topic="tech_ai",
                first_seen_at=pub,
                last_updated_at=pub,
                vi_article_count=1,
                en_article_count=0,
                centroid_embedding=encode_embedding_bytes(_unit_vec(5)),
            )
            s.add_all([src, cl])
            await s.flush()
            s.add(
                Article(
                    id=art_id,
                    source_id=1,
                    cluster_id=cid,
                    canonical_url="https://vne.test/protected-30d",
                    content_hash="a" * 64,
                    lang="vi",
                    title="Tin thường từng được v1 bảo vệ 30 ngày",
                    clean_content="Nội dung ngắn không đủ bằng chứng v2.",
                    published_at=pub,
                    topic="tech_ai",
                    chunk_count=1,
                    event_embedding=encode_embedding_bytes(_unit_vec(5)),
                )
            )
            await s.flush()
            # Previously protected under v1 until day 30 (still 20 days remaining!)
            s.add(
                Row(
                    article_id=art_id,
                    importance_score=88,
                    retention_tier="high_value",
                    score_breakdown={"source_diversity": 25},
                    decision_reasons=["score_threshold"],
                    retain_until=pub + timedelta(days=30),
                    evaluated_at=now - timedelta(days=2),
                    policy_version="v1",
                    is_cluster_representative=True,
                    sync_status="completed",
                    finalized=True,
                )
            )

        cfg_v2 = _v2_settings()
        await score_articles(sf, cfg_v2, backfill=True, now=now)
        async with sf() as s:
            row = await s.scalar(select(Row).where(Row.article_id == art_id))
            assert row is not None
            assert row.retention_tier == "pending_review"
            assert row.finalized is False
            assert row.sync_status == "blocked"
            assert row.retain_until is not None
            assert row.retain_until.replace(tzinfo=UTC) == pub + timedelta(days=30)
            assert "version_downgrade_blocked" in row.decision_reasons

        # Verify v1 baseline scores are completely unchanged when policy_version == "v1"
        v1_cfg = Settings(_env_file=None, news_retention_policy_version="v1")
        c_v1 = replace(
            _cand(1),
            entities=frozenset("abcdef"),
            relevant_entities=frozenset("abcdef"),
        )
        v1_dec = score_cluster([c_v1], v1_cfg)
        assert v1_dec[c_v1.id].importance_score == 36
    finally:
        await engine.dispose()
