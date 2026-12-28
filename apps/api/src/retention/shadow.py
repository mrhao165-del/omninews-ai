"""72-hour Shadow Mode observation runner, cross-store reconciler, and append-only journal verifier.

Enforces Spec 10 Section 6:
- Independent misconfiguration circuit breaker halting immediately if deletion is enabled.
- Strict separation between read-only previews (zero DB/Qdrant writes) and shadow observation
  (scoring + metadata sync + dry-run + cross-store UUID reconciliation, zero deletes).
- Append-only JSONL hourly telemetry with zero full article text and separate UUID manifests.
- Continuous 72-hour real UTC slot window verification (rejecting bunched runs, missing hours,
  release/policy drift, unexplained store mismatches, or missing manual audit samples).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sqlalchemy import func, select

from src.core.config import Settings
from src.core.retention import ensure_utc, get_utc_now
from src.db.models import Article, RetentionLog, RetentionOutbox
from src.db.models import ArticleRetentionDecision as Row
from src.retention.archive import Factory
from src.retention.audit import archive_report, run_scoring
from src.retention.policy import eligible
from src.retention.service import NewsRetentionService
from src.retention.single_source_v2 import compute_policy_config_hash

logger = structlog.get_logger(__name__)

MODAL_SCORING_BUDGET_SEC = 180.0
MODAL_TOTAL_BUDGET_SEC = 300.0
BUDGET_WARN_RATIO = 0.80
FREE_TIER_PG_LIMIT_BYTES = 500 * 1024 * 1024
FREE_TIER_QDRANT_LIMIT_BYTES = 1024 * 1024 * 1024
BYTES_PER_QDRANT_POINT_EST = 4096 + 512 + 1024  # dense f32 + sparse + payload/HNSW index est.


def _iso_utc(dt: datetime) -> str:
    return ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scheduled_hour_slot_utc(dt: datetime) -> str:
    utc = ensure_utc(dt)
    return utc.replace(minute=15, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _independently_eligible(
    *,
    published_at: datetime,
    decision: Row | None,
    now: datetime,
    settings: Settings,
) -> bool:
    """Recompute deletion eligibility purely in Python from raw fields (Spec 10 Section 6.2.1)."""
    pub = ensure_utc(published_at)
    if pub >= now - timedelta(days=settings.news_retention_days):
        return False
    if decision is None:
        return False
    if not decision.finalized:
        return False
    if decision.policy_version != settings.news_retention_policy_version:
        return False
    if decision.importance_score is None:
        return False
    if decision.sync_status != "completed":
        return False
    if decision.retain_until is None:
        return False
    retain_until = ensure_utc(decision.retain_until)
    if retain_until >= now:
        return False
    tier = decision.retention_tier
    if tier == "standard":
        return True
    if tier == "important":
        return pub < now - timedelta(days=settings.news_important_retention_days)
    if tier == "high_value":
        return pub < now - timedelta(days=settings.news_high_value_retention_days)
    return False


def _project_day30_storage(
    *,
    articles_rows: list[tuple[Article, Row | None]],
    now: datetime,
) -> dict[str, Any]:
    """Project steady-state day-30 PostgreSQL & Qdrant footprint from observed distribution."""
    total = len(articles_rows)
    if total == 0:
        return {
            "observed_daily_rate": 0.0,
            "projected_live_articles_day30": 0,
            "projected_pg_bytes": 0,
            "projected_qdrant_bytes": 0,
            "pg_free_tier_pct": 0.0,
            "qdrant_free_tier_pct": 0.0,
            "within_free_tier": True,
        }
    recent_7d = sum(
        1 for a, _ in articles_rows if ensure_utc(a.published_at) >= now - timedelta(days=7)
    )
    daily_rate = max(recent_7d / 7.0, total / 30.0)
    tier_counts: Counter[str] = Counter()
    total_text_bytes = 0
    total_chunks = 0
    for art, dec in articles_rows:
        tier = dec.retention_tier if dec is not None else "standard"
        tier_counts[tier if tier in {"standard", "important", "high_value"} else "standard"] += 1
        total_text_bytes += len(art.clean_content.encode("utf-8")) + len(art.title.encode("utf-8"))
        total_chunks += max(0, int(art.chunk_count or 0))

    avg_text_bytes = total_text_bytes / total
    avg_chunks = total_chunks / total
    s_share = tier_counts["standard"] / total
    i_share = tier_counts["important"] / total
    h_share = tier_counts["high_value"] / total
    avg_retention_days = 7.0 * s_share + 14.0 * i_share + 30.0 * h_share
    projected_live = int(round(daily_rate * avg_retention_days))
    # Include ~1.5x PG index/row overhead + 4096B event_embedding per article
    projected_pg_bytes = int(projected_live * (avg_text_bytes * 1.5 + 4096 + 1024))
    projected_qdrant_bytes = int(projected_live * avg_chunks * BYTES_PER_QDRANT_POINT_EST)
    return {
        "observed_daily_rate": round(daily_rate, 2),
        "tier_shares": {
            "standard": round(s_share, 4),
            "important": round(i_share, 4),
            "high_value": round(h_share, 4),
        },
        "avg_retention_days": round(avg_retention_days, 2),
        "avg_text_bytes": round(avg_text_bytes, 1),
        "avg_chunks_per_article": round(avg_chunks, 2),
        "projected_live_articles_day30": projected_live,
        "projected_pg_bytes": projected_pg_bytes,
        "projected_qdrant_bytes": projected_qdrant_bytes,
        "pg_free_tier_pct": round((projected_pg_bytes / FREE_TIER_PG_LIMIT_BYTES) * 100.0, 2),
        "qdrant_free_tier_pct": round(
            (projected_qdrant_bytes / FREE_TIER_QDRANT_LIMIT_BYTES) * 100.0, 2
        ),
        "within_free_tier": (
            projected_pg_bytes < FREE_TIER_PG_LIMIT_BYTES * 0.85
            and projected_qdrant_bytes < FREE_TIER_QDRANT_LIMIT_BYTES * 0.85
        ),
    }


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def _write_json(path: Path, payload: dict[str, Any], *, ensure_ascii: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=ensure_ascii, indent=2),
        encoding="utf-8",
    )


async def run_shadow_observation_tick(
    factory: Factory,
    settings: Settings,
    *,
    qdrant_client: AsyncQdrantClient | None = None,
    now_utc: datetime | None = None,
    git_sha: str = "",
    read_only: bool = False,
    attempt: int = 1,
    log_path: Path | None = None,
    manifest_dir: Path | None = None,
    baseline_in_path: Path | None = None,
    baseline_out_path: Path | None = None,
    manual_review_counts: dict[str, int] | None = None,
    persist_to_db: bool = False,
) -> dict[str, Any]:
    """Execute one hourly shadow observation or read-only preview tick (zero-delete)."""
    t_total = time.monotonic()
    now = ensure_utc(now_utc) if now_utc is not None else get_utc_now()
    run_id = str(uuid4())
    config_hash = compute_policy_config_hash(settings)
    mode = "read_only_preview" if read_only else "shadow_observe"
    scheduled_slot = _scheduled_hour_slot_utc(now)

    # Independent stop circuit breaker: NEVER allow delete flag ON during shadow observation!
    if settings.news_retention_delete_enabled:
        halted = {
            "status": "HALTED_DELETE_MISCONFIGURED",
            "stop_triggered": True,
            "stop_reasons": ["NEWS_RETENTION_DELETE_ENABLED is true during shadow observation"],
            "mode": mode,
            "run_id": run_id,
            "attempt": attempt,
            "scheduled_hour_utc": scheduled_slot,
            "actual_run_utc": _iso_utc(now),
            "app_env": settings.app_env,
            "git_sha": git_sha,
            "policy_version": settings.news_retention_policy_version,
            "config_hash": config_hash,
            "delete_enabled": True,
            "actual_deleted": 0,
            "qdrant_verified": False,
            "healthy": False,
        }
        if log_path is not None:
            await asyncio.to_thread(_append_jsonl, log_path, halted)
        logger.error("shadow_mode_halted_delete_enabled", run_id=run_id)
        return halted

    scoring_ms = 0.0
    scoring_telemetry: dict[str, Any] = {}
    errors: list[str] = []
    if not read_only and settings.news_importance_scoring_enabled:
        t_score = time.monotonic()
        try:
            scoring_telemetry = await asyncio.wait_for(
                run_scoring(
                    factory, settings, backfill=False, qdrant_client=qdrant_client, now=now
                ),
                timeout=MODAL_SCORING_BUDGET_SEC,
            )
        except Exception as exc:
            errors.append(f"scoring_error:{type(exc).__name__}:{exc}"[:280])
        scoring_ms = round((time.monotonic() - t_score) * 1000.0, 2)

    svc = NewsRetentionService(settings=settings, qdrant_client=qdrant_client)
    async with factory() as session:
        dry = await svc.dry_run(session, now_utc=now)
        sql_eligible_ids = set(
            (await session.scalars(select(Article.id).where(eligible(now, settings)))).all()
        )
        rows = list(
            (
                await session.execute(
                    select(Article, Row)
                    .outerjoin(Row, Row.article_id == Article.id)
                    .order_by(Article.id)
                )
            ).all()
        )
        outbox_pending = int(
            (
                await session.scalar(
                    select(func.count(RetentionOutbox.id)).where(
                        RetentionOutbox.status == "pending"
                    )
                )
            )
            or 0
        )

    independent_eligible_ids: set[UUID] = set()
    candidates_by_tier: Counter[str] = Counter()
    all_article_ids: set[str] = set()
    manifest_candidates: list[dict[str, Any]] = []
    finalized_count = 0
    pending_review_count = 0
    max_pending_age_hours = 0.0
    sync_deferred_open = 0

    for art, dec in rows:
        all_article_ids.add(str(art.id))
        pub = ensure_utc(art.published_at)
        is_elig = _independently_eligible(
            published_at=pub, decision=dec, now=now, settings=settings
        )
        if is_elig:
            independent_eligible_ids.add(art.id)
            tier_name = dec.retention_tier if dec is not None else "unknown"
            candidates_by_tier[tier_name] += 1
            manifest_candidates.append(
                {
                    "article_id": str(art.id),
                    "retention_tier": tier_name,
                    "retain_until": _iso_utc(dec.retain_until)
                    if dec and dec.retain_until
                    else None,
                    "decision_reasons": list(dec.decision_reasons) if dec else [],
                }
            )
        if dec is not None and dec.finalized:
            finalized_count += 1
        if dec is None or dec.retention_tier == "pending_review":
            pending_review_count += 1
            overdue_h = (now - pub).total_seconds() / 3600.0 - 168.0
            if overdue_h > 0:
                max_pending_age_hours = max(max_pending_age_hours, overdue_h)
        if dec is not None and dec.sync_status == "pending":
            sync_deferred_open += 1

    reconciliation_mismatch = len(sql_eligible_ids ^ independent_eligible_ids)
    if reconciliation_mismatch > 0:
        errors.append(
            f"eligibility_reconciliation_mismatch:sql={len(sql_eligible_ids)},"
            f"independent={len(independent_eligible_ids)}"
        )

    # Compare against T0 baseline snapshot to prove zero protected article/point loss!
    lost_articles = 0
    lost_qdrant_points = 0
    baseline = (
        await asyncio.to_thread(_read_json_if_exists, baseline_in_path)
        if baseline_in_path is not None
        else None
    )
    if baseline is not None:
        prev_ids = set(baseline.get("article_ids", []))
        missing_ids = prev_ids - all_article_ids
        lost_articles = len(missing_ids)
        if lost_articles > 0:
            errors.append(f"baseline_articles_lost:{lost_articles}")

        prev_points_map: dict[str, int] = baseline.get("qdrant_points_by_article", {})
        if prev_points_map and dry.qdrant_verified:
            qdrant, own_q = svc._open_qdrant()
            try:
                if qdrant is not None:
                    check_ids = list(prev_points_map.keys())
                    for start in range(0, len(check_ids), 100):
                        chunk = check_ids[start : start + 100]
                        res = await qdrant.count(
                            collection_name=settings.qdrant_collection,
                            count_filter=Filter(
                                must=[FieldCondition(key="article_id", match=MatchAny(any=chunk))]
                            ),
                            exact=True,
                        )
                        expected_pts = sum(prev_points_map[uid] for uid in chunk)
                        if int(res.count) < expected_pts:
                            lost_qdrant_points += expected_pts - int(res.count)
            finally:
                if own_q and qdrant is not None:
                    await qdrant.close()
            if lost_qdrant_points > 0:
                errors.append(f"baseline_qdrant_points_lost:{lost_qdrant_points}")

    # Optionally save T0 baseline ID & Qdrant point inventory (zero article text!)
    baseline_id_hash = hashlib.sha256(
        "\n".join(sorted(all_article_ids)).encode("utf-8")
    ).hexdigest()
    if baseline_out_path is not None:
        q_pts_map: dict[str, int] = {str(a.id): int(a.chunk_count or 0) for a, _ in rows}
        await asyncio.to_thread(
            _write_json,
            baseline_out_path,
            {
                "captured_at_utc": _iso_utc(now),
                "policy_version": settings.news_retention_policy_version,
                "config_hash": config_hash,
                "article_count": len(all_article_ids),
                "article_ids_sha256": baseline_id_hash,
                "article_ids": sorted(all_article_ids),
                "qdrant_points_by_article": q_pts_map,
            },
        )

    rep = await archive_report(factory, settings, now=now)
    day30_projection = _project_day30_storage(articles_rows=[(a, d) for a, d in rows], now=now)
    total_ms = round((time.monotonic() - t_total) * 1000.0, 2)
    budget_warn_80pct = (
        scoring_ms >= MODAL_SCORING_BUDGET_SEC * BUDGET_WARN_RATIO * 1000.0
        or total_ms >= MODAL_TOTAL_BUDGET_SEC * BUDGET_WARN_RATIO * 1000.0
    )

    stop_reasons: list[str] = []
    if outbox_pending > 0:
        stop_reasons.append(f"pending_delete_outbox:{outbox_pending}")
    if lost_articles > 0 or lost_qdrant_points > 0:
        stop_reasons.append(f"data_loss:pg={lost_articles},qdrant={lost_qdrant_points}")
    if reconciliation_mismatch > 0:
        stop_reasons.append(f"reconciliation_mismatch:{reconciliation_mismatch}")
    if not dry.qdrant_verified:
        stop_reasons.append("qdrant_unverified")

    entry: dict[str, Any] = {
        "status": "STOP_TRIGGERED" if stop_reasons else "OK",
        "stop_triggered": bool(stop_reasons),
        "stop_reasons": stop_reasons,
        "mode": mode,
        "run_id": run_id,
        "attempt": attempt,
        "scheduled_hour_utc": scheduled_slot,
        "actual_run_utc": _iso_utc(now),
        "app_env": settings.app_env,
        "git_sha": git_sha,
        "policy_version": settings.news_retention_policy_version,
        "config_hash": config_hash,
        "delete_enabled": False,
        "scoring_ms": scoring_ms,
        "total_ms": total_ms,
        "budget_warn_80pct": budget_warn_80pct,
        "newly_evaluated": int(scoring_telemetry.get("evaluated", 0)),
        "finalized_count": finalized_count,
        "pending_review_count": pending_review_count,
        "max_pending_age_hours": round(max_pending_age_hours, 2),
        "sync_deferred": sync_deferred_open,
        "aged_gt_7d_total": int(rep["counts"].get("aged_gt_7d", 0)),
        "eligible_deletion_candidates": len(independent_eligible_ids),
        "candidates_by_tier": dict(candidates_by_tier),
        "expired_qdrant_points": dry.expired_qdrant_points,
        "qdrant_verified": dry.qdrant_verified,
        "actual_deleted": 0,
        "lost_articles": lost_articles,
        "lost_qdrant_points": lost_qdrant_points,
        "outbox_pending": outbox_pending,
        "reconciliation_mismatch": reconciliation_mismatch,
        "article_ids_sha256": baseline_id_hash,
        "day30_projection": day30_projection,
        "manual_review_counts": manual_review_counts or {},
        "errors": errors,
        "healthy": not stop_reasons and not errors,
    }

    if persist_to_db and not read_only:
        async with factory.begin() as session:
            session.add(
                RetentionLog(
                    created_at=now,
                    policy_version=settings.news_retention_policy_version,
                    kind="shadow_tick",
                    checkpoint=None,
                    totals=entry,
                )
            )
    if log_path is not None:
        await asyncio.to_thread(_append_jsonl, log_path, entry)
    if manifest_dir is not None:
        safe_slot = scheduled_slot.replace(":", "-")
        m_path = manifest_dir / f"shadow_manifest_{safe_slot}_{run_id[:8]}.json"
        await asyncio.to_thread(
            _write_json,
            m_path,
            {
                "run_id": run_id,
                "scheduled_hour_utc": scheduled_slot,
                "policy_version": settings.news_retention_policy_version,
                "config_hash": config_hash,
                "eligible_candidates": manifest_candidates,
            },
            ensure_ascii=False,
        )
    return entry


def verify_shadow_records(
    raw_records: list[dict[str, Any]],
    *,
    min_hours: int = 72,
    min_manual_deletion_samples: int = 20,
    min_manual_single_source_samples: int = 10,
) -> dict[str, Any]:
    """Verify a continuous >=72h sequence of Shadow Mode records (Spec 10 Section 6.2 & 6.3)."""
    if not raw_records:
        return {"status": "BLOCKED", "reasons": ["Shadow journal is empty"]}

    no_go_reasons: list[str] = []
    blocked_reasons: list[str] = []

    # Check hard stop violations across ALL attempts (even retries!)
    for rec in raw_records:
        if rec.get("stop_triggered"):
            no_go_reasons.append(f"stop_triggered:{rec.get('stop_reasons')}")
        if int(rec.get("actual_deleted", 0)) > 0:
            no_go_reasons.append(f"actual_deletion_detected:{rec.get('actual_deleted')}")
        if int(rec.get("lost_articles", 0)) > 0 or int(rec.get("lost_qdrant_points", 0)) > 0:
            no_go_reasons.append("protected_data_loss_detected")
        if int(rec.get("reconciliation_mismatch", 0)) > 0:
            no_go_reasons.append("eligibility_reconciliation_mismatch")

    # Ensure constant release SHA, policy version, and config hash across window
    releases = {
        (rec.get("git_sha"), rec.get("policy_version"), rec.get("config_hash"))
        for rec in raw_records
    }
    if len(releases) > 1:
        blocked_reasons.append(f"release_or_policy_changed_mid_window:{len(releases)}")

    # Deduplicate retries per (policy_version, app_env, scheduled_hour_utc), keeping last attempt
    by_slot: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in raw_records:
        key = (
            str(rec.get("policy_version", "")),
            str(rec.get("app_env", "")),
            str(rec.get("scheduled_hour_utc", "")),
        )
        by_slot[key] = rec

    ordered = sorted(
        by_slot.values(),
        key=lambda r: datetime.fromisoformat(str(r["scheduled_hour_utc"]).replace("Z", "+00:00")),
    )
    slot_dts = [
        datetime.fromisoformat(str(r["scheduled_hour_utc"]).replace("Z", "+00:00")) for r in ordered
    ]
    actual_dts = [
        datetime.fromisoformat(str(r["actual_run_utc"]).replace("Z", "+00:00")) for r in raw_records
    ]

    # Check exact consecutive hourly continuity (zero skipped hours!)
    gaps = 0
    for prev_dt, cur_dt in zip(slot_dts, slot_dts[1:], strict=False):
        if cur_dt - prev_dt != timedelta(hours=1):
            gaps += 1
    if gaps > 0:
        blocked_reasons.append(f"missing_hourly_slots:{gaps}_gap(s)")

    unique_hours = len(ordered)
    if unique_hours < min_hours:
        blocked_reasons.append(f"insufficient_consecutive_hours:{unique_hours}/{min_hours}")

    elapsed_hours = (max(actual_dts) - min(actual_dts)).total_seconds() / 3600.0
    if elapsed_hours < float(min_hours):
        blocked_reasons.append(f"elapsed_wall_clock_lt_{min_hours}h:{elapsed_hours:.2f}h")

    for rec in ordered:
        if not rec.get("qdrant_verified"):
            blocked_reasons.append(f"qdrant_unverified_at:{rec.get('scheduled_hour_utc')}")
            break
        if rec.get("errors"):
            blocked_reasons.append(f"unresolved_error_at:{rec.get('scheduled_hour_utc')}")
            break

    final_rec = ordered[-1]
    if int(final_rec.get("outbox_pending", 0)) > 0:
        blocked_reasons.append(f"final_outbox_pending:{final_rec.get('outbox_pending')}")
    if int(final_rec.get("sync_deferred", 0)) > 0:
        blocked_reasons.append(f"final_sync_deferred:{final_rec.get('sync_deferred')}")
    if float(final_rec.get("max_pending_age_hours", 0.0)) > 0.0:
        blocked_reasons.append(
            f"final_overdue_pending_review:{final_rec.get('max_pending_age_hours')}h"
        )

    manual = final_rec.get("manual_review_counts") or {}
    del_vi = int(manual.get("deletion_candidates_vi", 0))
    del_en = int(manual.get("deletion_candidates_en", 0))
    ss_vi = int(manual.get("single_source_extended_vi", 0))
    ss_en = int(manual.get("single_source_extended_en", 0))
    if (del_vi + del_en) < min_manual_deletion_samples or del_vi == 0 or del_en == 0:
        blocked_reasons.append(
            f"insufficient_manual_deletion_samples:vi={del_vi},en={del_en},"
            f"required>={min_manual_deletion_samples}"
        )
    if (ss_vi + ss_en) < min_manual_single_source_samples or ss_vi == 0 or ss_en == 0:
        blocked_reasons.append(
            f"insufficient_manual_single_source_samples:vi={ss_vi},en={ss_en},"
            f"required>={min_manual_single_source_samples}"
        )

    if no_go_reasons:
        status = "NO-GO"
    elif blocked_reasons:
        status = "BLOCKED"
    else:
        status = "READY_FOR_REVIEW"

    return {
        "status": status,
        "t0_utc": _iso_utc(min(actual_dts)),
        "t_end_utc": _iso_utc(max(actual_dts)),
        "unique_hourly_slots": unique_hours,
        "elapsed_hours": round(elapsed_hours, 2),
        "gaps": gaps,
        "no_go_reasons": no_go_reasons,
        "blocked_reasons": blocked_reasons,
        "final_projection": final_rec.get("day30_projection", {}),
    }


def verify_shadow_window(
    log_path: Path,
    *,
    min_hours: int = 72,
    min_manual_deletion_samples: int = 20,
    min_manual_single_source_samples: int = 10,
) -> dict[str, Any]:
    """Verify a continuous >=72h Shadow Mode JSONL journal (Spec 10 Section 6.2 & 6.3)."""
    if not log_path.is_file():
        return {"status": "BLOCKED", "reasons": [f"Shadow journal not found: {log_path}"]}
    raw_records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return verify_shadow_records(
        raw_records,
        min_hours=min_hours,
        min_manual_deletion_samples=min_manual_deletion_samples,
        min_manual_single_source_samples=min_manual_single_source_samples,
    )


async def verify_shadow_window_from_db(
    factory: Factory,
    *,
    policy_version: str | None = None,
    min_hours: int = 72,
    min_manual_deletion_samples: int = 20,
    min_manual_single_source_samples: int = 10,
) -> dict[str, Any]:
    """Verify >=72h continuous Shadow Mode ticks persisted durably in retention_logs."""
    stmt = (
        select(RetentionLog)
        .where(RetentionLog.kind == "shadow_tick")
        .order_by(RetentionLog.created_at.asc(), RetentionLog.id.asc())
    )
    if policy_version:
        stmt = stmt.where(RetentionLog.policy_version == policy_version)
    async with factory() as session:
        rows = list((await session.scalars(stmt)).all())
    records = [dict(row.totals) for row in rows if isinstance(row.totals, dict)]
    return verify_shadow_records(
        records,
        min_hours=min_hours,
        min_manual_deletion_samples=min_manual_deletion_samples,
        min_manual_single_source_samples=min_manual_single_source_samples,
    )
