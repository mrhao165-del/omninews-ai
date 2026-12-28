"""Shadow mode safety locks, backfill-ready hardening, and 72-hour window verification tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct
from sqlalchemy import func, select

from src.core.config import Settings
from src.db.models import Article, EventCluster, RetentionLog, RetentionOutbox, Source
from src.db.models import ArticleRetentionDecision as Row
from src.nlp.enrichment import encode_embedding_bytes
from src.retention.audit import mark_backfill_ready
from src.retention.policy import deletion_allowed
from src.retention.service import NewsRetentionService
from src.retention.shadow import run_shadow_observation_tick, verify_shadow_window
from src.retention.single_source_v2 import V2_DEFAULT_POLICY_VERSION
from src.vector.qdrant_setup import ensure_qdrant_collection
from tests.test_weekly_retention_acceptance import _make_mem_db, _unit_vec

NOW = datetime(2026, 12, 28, 12, 15, 0, tzinfo=UTC)


@pytest.mark.asyncio
async def test_shadow_mode_blocks_forced_misconfiguration_and_outbox_drain(tmp_path: Path) -> None:
    """Spec 10 Section 6.1: Forced delete_enabled=true in shadow mode halts with 0 deletes."""
    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    misconfig = Settings(
        _env_file=None,
        app_env="test",
        news_retention_policy_version=V2_DEFAULT_POLICY_VERSION,
        news_retention_shadow_mode=True,
        news_retention_delete_enabled=True,  # Deliberate misconfiguration!
        news_importance_scoring_enabled=True,
        news_intelligent_retention_enabled=True,
    )
    assert deletion_allowed(misconfig) is False

    art_id = uuid4()
    cid = uuid4()
    try:
        await ensure_qdrant_collection(qdrant, misconfig.qdrant_collection)
        async with sf.begin() as s:
            s.add(
                Source(
                    id=1,
                    slug="vne_sohoa",
                    name="VnExpress",
                    lang="vi",
                    feed_url="https://vne.test/rss",
                    default_topic="tech_ai",
                )
            )
            s.add(
                EventCluster(
                    id=cid,
                    canonical_title_vi="Cụm cũ",
                    primary_topic="tech_ai",
                    first_seen_at=NOW - timedelta(days=10),
                    last_updated_at=NOW - timedelta(days=10),
                    vi_article_count=1,
                    en_article_count=0,
                    centroid_embedding=encode_embedding_bytes(_unit_vec(1)),
                )
            )
            await s.flush()
            s.add(
                Article(
                    id=art_id,
                    source_id=1,
                    cluster_id=cid,
                    canonical_url="https://vne.test/old",
                    content_hash="1" * 64,
                    lang="vi",
                    title="Tin cũ",
                    clean_content="Nội dung cũ",
                    published_at=NOW - timedelta(days=10),
                    topic="tech_ai",
                    chunk_count=1,
                    event_embedding=encode_embedding_bytes(_unit_vec(1)),
                )
            )
            await s.flush()
            s.add(
                Row(
                    article_id=art_id,
                    importance_score=30,
                    retention_tier="standard",
                    score_breakdown={},
                    decision_reasons=[],
                    retain_until=NOW - timedelta(days=3),
                    evaluated_at=NOW - timedelta(days=2),
                    policy_version=V2_DEFAULT_POLICY_VERSION,
                    is_cluster_representative=False,
                    sync_status="completed",
                    finalized=True,
                )
            )
            s.add(
                RetentionLog(
                    kind="ready",
                    checkpoint=f"backfill:{V2_DEFAULT_POLICY_VERSION}",
                    policy_version=V2_DEFAULT_POLICY_VERSION,
                )
            )
            # Pre-existing pending delete outbox row MUST NOT be drained under shadow mode!
            s.add(RetentionOutbox(article_id=uuid4(), status="pending"))

        await qdrant.upsert(
            misconfig.qdrant_collection,
            points=[
                PointStruct(
                    id=str(art_id),
                    vector={"dense": _unit_vec(1)},
                    payload={"article_id": str(art_id)},
                )
            ],
        )

        # 1. Direct NewsRetentionService.apply() refuses to delete or drain outbox
        svc = NewsRetentionService(settings=misconfig, qdrant_client=qdrant)
        rep = await svc.apply(sf, now_utc=NOW)
        assert rep.articles_deleted == 0
        assert rep.outbox_completed == 0
        assert rep.noop_reason and "SHADOW_MODE_ACTIVE" in rep.noop_reason
        assert any("SHADOW_MODE_MISCONFIGURED" in e for e in rep.errors)

        # 2. run_shadow_observation_tick halts immediately and logs stop_triggered=True
        log_file = tmp_path / "shadow.jsonl"
        tick = await run_shadow_observation_tick(
            sf, misconfig, qdrant_client=qdrant, now_utc=NOW, log_path=log_file
        )
        assert tick["status"] == "HALTED_DELETE_MISCONFIGURED"
        assert tick["stop_triggered"] is True
        assert tick["actual_deleted"] == 0

        # Both PostgreSQL article, outbox row, and Qdrant point remain untouched!
        async with sf() as s:
            assert int((await s.scalar(select(func.count(Article.id)))) or 0) == 1
            assert int((await s.scalar(select(func.count(RetentionOutbox.id)))) or 0) == 1
        assert (await qdrant.count(misconfig.qdrant_collection)).count == 1
    finally:
        await qdrant.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_mark_backfill_ready_rejects_pending_review_and_pending_outbox() -> None:
    """Spec 10 Section 2 & 6.1: backfill_ready must be False if pending_review or outbox exists."""
    engine, sf = await _make_mem_db()
    cfg = Settings(
        _env_file=None,
        app_env="test",
        news_retention_policy_version=V2_DEFAULT_POLICY_VERSION,
    )
    art_id = uuid4()
    try:
        async with sf.begin() as s:
            s.add(
                Source(
                    id=1,
                    slug="vne_sohoa",
                    name="VnExpress",
                    lang="vi",
                    feed_url="https://vne.test/rss",
                    default_topic="tech_ai",
                )
            )
            await s.flush()
            s.add(
                Article(
                    id=art_id,
                    source_id=1,
                    canonical_url="https://vne.test/p",
                    content_hash="2" * 64,
                    lang="vi",
                    title="Pending",
                    clean_content="Body",
                    published_at=NOW - timedelta(days=8),
                    topic="tech_ai",
                    chunk_count=1,
                )
            )
            await s.flush()
            s.add(
                Row(
                    article_id=art_id,
                    importance_score=None,
                    retention_tier="pending_review",
                    score_breakdown={},
                    decision_reasons=["unclustered_or_incomplete_nlp"],
                    retain_until=None,
                    evaluated_at=NOW,
                    policy_version=V2_DEFAULT_POLICY_VERSION,
                    is_cluster_representative=False,
                    sync_status="blocked",
                    finalized=False,
                )
            )
        assert await mark_backfill_ready(sf, cfg) is False

        # Resolve pending_review -> completed, but add pending RetentionOutbox -> STILL False!
        async with sf.begin() as s:
            row = await s.get(Row, art_id)
            assert row is not None
            row.importance_score = 35
            row.retention_tier = "standard"
            row.retain_until = NOW - timedelta(days=1)
            row.sync_status = "completed"
            row.finalized = True
            s.add(RetentionOutbox(article_id=uuid4(), status="pending"))
        assert await mark_backfill_ready(sf, cfg) is False

        # Clear pending outbox -> NOW True!
        async with sf.begin() as s:
            for ob in (await s.scalars(select(RetentionOutbox))).all():
                ob.status = "completed"
        assert await mark_backfill_ready(sf, cfg) is True
    finally:
        await engine.dispose()


def test_verify_shadow_window_rejects_bunched_gaps_drift_and_accepts_72h(tmp_path: Path) -> None:
    """Spec 10 Section 6.2 & 6.3: Strict 72 consecutive UTC hours + >=72h wall-clock elapsed."""
    t0 = datetime(2026, 12, 25, 0, 15, tzinfo=UTC)

    def _rec(slot_dt: datetime, actual_dt: datetime, **extra: object) -> dict[str, object]:
        base: dict[str, object] = {
            "status": "OK",
            "stop_triggered": False,
            "stop_reasons": [],
            "mode": "shadow_observe",
            "run_id": str(uuid4()),
            "attempt": 1,
            "scheduled_hour_utc": slot_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "actual_run_utc": actual_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "app_env": "staging",
            "git_sha": "abc1234",
            "policy_version": V2_DEFAULT_POLICY_VERSION,
            "config_hash": "h" * 64,
            "qdrant_verified": True,
            "actual_deleted": 0,
            "lost_articles": 0,
            "lost_qdrant_points": 0,
            "outbox_pending": 0,
            "sync_deferred": 0,
            "max_pending_age_hours": 0.0,
            "reconciliation_mismatch": 0,
            "errors": [],
            "manual_review_counts": {
                "deletion_candidates_vi": 10,
                "deletion_candidates_en": 10,
                "single_source_extended_vi": 5,
                "single_source_extended_en": 5,
            },
        }
        base.update(extra)
        return base

    # 1. 72 bunched runs inside 1 hour -> BLOCKED!
    bunched = tmp_path / "bunched.jsonl"
    bunched.write_text(
        "\n".join(json.dumps(_rec(t0, t0 + timedelta(seconds=i * 30))) for i in range(72)),
        encoding="utf-8",
    )
    res_bunched = verify_shadow_window(bunched)
    assert res_bunched["status"] == "BLOCKED"
    assert any("insufficient_consecutive_hours" in r for r in res_bunched["blocked_reasons"])

    # 2. Missing 1 hour gap -> BLOCKED!
    gapped = tmp_path / "gapped.jsonl"
    rows_gap = [
        _rec(t0 + timedelta(hours=h), t0 + timedelta(hours=h)) for h in range(73) if h != 10
    ]
    gapped.write_text("\n".join(json.dumps(r) for r in rows_gap), encoding="utf-8")
    res_gap = verify_shadow_window(gapped)
    assert res_gap["status"] == "BLOCKED"
    assert res_gap["gaps"] == 1

    # 3. Any actual deletion -> NO-GO!
    deleted_log = tmp_path / "deleted.jsonl"
    rows_del = [_rec(t0 + timedelta(hours=h), t0 + timedelta(hours=h)) for h in range(73)]
    rows_del[5]["actual_deleted"] = 1
    deleted_log.write_text("\n".join(json.dumps(r) for r in rows_del), encoding="utf-8")
    assert verify_shadow_window(deleted_log)["status"] == "NO-GO"

    # 4. 72 consecutive slots (T0..T0+72h) + retry dedup + manual samples -> READY_FOR_REVIEW
    valid_log = tmp_path / "valid_72h.jsonl"
    rows_ok = [_rec(t0 + timedelta(hours=h), t0 + timedelta(hours=h)) for h in range(73)]
    # Add a transient retry attempt on hour 3 that succeeded on attempt 2
    rows_ok.insert(
        3,
        _rec(
            t0 + timedelta(hours=3),
            t0 + timedelta(hours=3, minutes=2),
            attempt=1,
            errors=["tmp"],
        ),
    )
    valid_log.write_text("\n".join(json.dumps(r) for r in rows_ok), encoding="utf-8")
    res_ok = verify_shadow_window(valid_log)
    assert res_ok["status"] == "READY_FOR_REVIEW"
    assert res_ok["unique_hourly_slots"] == 73
    assert res_ok["elapsed_hours"] == 72.0
    assert res_ok["gaps"] == 0


@pytest.mark.asyncio
async def test_shadow_mode_durable_db_persistence_and_verify_from_db() -> None:
    """Modal serverless shadow ticks persist durably in retention_logs and verify from DB."""
    from src.db.models import RetentionLog
    from src.retention.shadow import verify_shadow_window_from_db

    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    now = datetime(2026, 12, 28, 12, 15, tzinfo=UTC)
    cfg = Settings(
        _env_file=None,
        app_env="test",
        qdrant_collection="shadow_db_persist_test",
        news_retention_policy_version=V2_DEFAULT_POLICY_VERSION,
        news_importance_scoring_enabled=False,
        news_intelligent_retention_enabled=True,
        news_retention_shadow_mode=True,
        news_retention_delete_enabled=False,
    )
    try:
        await ensure_qdrant_collection(qdrant, cfg.qdrant_collection)
        # 1. read_only=True MUST NOT write to retention_logs even when persist_to_db=True
        await run_shadow_observation_tick(
            sf,
            cfg,
            qdrant_client=qdrant,
            now_utc=now,
            git_sha="sha_db",
            read_only=True,
            persist_to_db=True,
        )
        async with sf() as s:
            assert len(list((await s.scalars(select(RetentionLog))).all())) == 0

        # 2. shadow_observe with persist_to_db=True persists 3 consecutive hourly ticks cleanly
        manual = {
            "deletion_candidates_vi": 10,
            "deletion_candidates_en": 10,
            "single_source_extended_vi": 5,
            "single_source_extended_en": 5,
        }
        for h in range(3):
            res = await run_shadow_observation_tick(
                sf,
                cfg,
                qdrant_client=qdrant,
                now_utc=now + timedelta(hours=h),
                git_sha="sha_db",
                read_only=False,
                manual_review_counts=manual,
                persist_to_db=True,
            )
            assert res["healthy"] is True

        ver_2h = await verify_shadow_window_from_db(
            sf,
            policy_version=V2_DEFAULT_POLICY_VERSION,
            min_hours=2,
        )
        assert ver_2h["status"] == "READY_FOR_REVIEW"
        assert ver_2h["unique_hourly_slots"] == 3
        assert ver_2h["gaps"] == 0

        ver_72h = await verify_shadow_window_from_db(
            sf,
            policy_version=V2_DEFAULT_POLICY_VERSION,
            min_hours=72,
        )
        assert ver_72h["status"] == "BLOCKED"
    finally:
        await qdrant.close()
        await engine.dispose()
