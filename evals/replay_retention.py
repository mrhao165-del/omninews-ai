"""Deterministic offline snapshot replay & 9-pair calibration grid runner (Spec 10 Section 5.1).

Operates strictly on isolated local snapshot JSON files with fixed virtual decision clocks
(T = published_at + 168h). Never connects to production databases, never reads cached DB
decisions, and resets simulation state completely between runs.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "api"))

from evals.evaluate_retention import (  # noqa: E402
    Label,
    Prediction,
    Report,
    SidecarMetaRow,
    evaluate,
    load_labels,
    load_sidecar,
)
from src.core.config import Settings  # noqa: E402
from src.core.retention import ensure_utc  # noqa: E402
from src.ingestion.quality_gate import compute_text_simhash  # noqa: E402
from src.retention.scoring import Candidate, score_cluster_detailed  # noqa: E402
from src.retention.single_source_v2 import (  # noqa: E402
    V2_DEFAULT_POLICY_VERSION,
    compute_policy_config_hash,
)

GRID_IMPORTANT_THRESHOLDS: tuple[int, ...] = (55, 60, 65)
GRID_HIGH_VALUE_THRESHOLDS: tuple[int, ...] = (75, 80, 85)


class SnapshotArticle(BaseModel):
    model_config = ConfigDict(extra="ignore")
    article_id: UUID
    published_at: AwareDatetime
    ingested_at: AwareDatetime | None = None
    source_slug: str = Field(min_length=1)
    lang: str
    title: str
    lead_excerpt: str | None = None
    clean_content: str
    cluster_id: UUID | None = None
    chunk_count: int = Field(default=1, ge=0)
    entities: list[str] = Field(default_factory=list)
    event_embedding_b64: str | None = None


class SnapshotFile(BaseModel):
    model_config = ConfigDict(extra="ignore")
    snapshot_id: str = Field(min_length=1)
    created_at_utc: AwareDatetime
    sha256: str | None = None
    articles: list[SnapshotArticle]


def compute_snapshot_sha256(articles: list[SnapshotArticle]) -> str:
    canonical = [
        {
            "article_id": str(a.article_id),
            "published_at": ensure_utc(a.published_at).isoformat(),
            "source_slug": a.source_slug,
            "lang": a.lang,
            "cluster_id": str(a.cluster_id) if a.cluster_id else None,
        }
        for a in sorted(articles, key=lambda x: str(x.article_id))
    ]
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_snapshot(path: Path) -> SnapshotFile:
    snap = SnapshotFile.model_validate_json(path.read_bytes())
    computed = compute_snapshot_sha256(snap.articles)
    if snap.sha256 and snap.sha256 != computed:
        raise ValueError(f"Snapshot SHA-256 mismatch: expected={snap.sha256}, computed={computed}")
    return snap.model_copy(update={"sha256": computed})


def _decode_b64_embedding(raw: str | None) -> bytes | None:
    if not raw:
        return None
    return base64.b64decode(raw.encode("ascii"))


def replay_snapshot(
    snapshot: SnapshotFile,
    *,
    policy_version: str = V2_DEFAULT_POLICY_VERSION,
    single_source_important_threshold: int = 60,
    single_source_high_value_threshold: int = 80,
    target_article_ids: set[UUID] | None = None,
) -> tuple[Report, dict[str, dict[str, Any]]]:
    """Replay snapshot deterministically at T = published_at + 168h for every target article."""
    settings = Settings(
        _env_file=None,
        app_env="test",
        news_retention_policy_version=policy_version,
        news_single_source_important_threshold=single_source_important_threshold,
        news_single_source_high_value_threshold=single_source_high_value_threshold,
    )
    config_hash = compute_policy_config_hash(settings)

    # Index global entity mentions across snapshot for causal 7-day entity relevance lookup
    mentions: dict[str, list[tuple[datetime, datetime, UUID]]] = defaultdict(list)
    by_cluster: dict[UUID, list[SnapshotArticle]] = defaultdict(list)
    for art in snapshot.articles:
        pub = ensure_utc(art.published_at)
        ing = ensure_utc(art.ingested_at) if art.ingested_at is not None else pub
        if art.cluster_id is not None:
            by_cluster[art.cluster_id].append(art)
            for ent in art.entities:
                mentions[ent].append((pub, ing, art.cluster_id))
        else:
            by_cluster[art.article_id].append(art)

    targets = [
        a
        for a in sorted(snapshot.articles, key=lambda x: (ensure_utc(x.published_at), x.article_id))
        if target_article_ids is None or a.article_id in target_article_ids
    ]

    predictions: list[Prediction] = []
    diagnostics_out: dict[str, dict[str, Any]] = {}

    for target in targets:
        target_pub = ensure_utc(target.published_at)
        decision_t = target_pub + timedelta(days=7)
        window_start = decision_t - timedelta(days=7)

        # Strict temporal causality: include target itself + peers that existed at <= T!
        group_members = by_cluster[target.cluster_id or target.article_id]
        causal_members = [
            m
            for m in group_members
            if m.article_id == target.article_id
            or (
                ensure_utc(m.published_at) <= decision_t
                and (m.ingested_at is None or ensure_utc(m.ingested_at) <= decision_t)
            )
        ]

        candidates: list[Candidate] = []
        for m in causal_members:
            m_pub = ensure_utc(m.published_at)
            m_ents = frozenset(m.entities)
            rel_ents = frozenset(
                name
                for name in m_ents
                if len(
                    {
                        cid
                        for at_pub, at_ing, cid in mentions[name]
                        if window_start <= at_pub <= decision_t and at_ing <= decision_t
                    }
                )
                >= 3
            )
            candidates.append(
                Candidate(
                    id=m.article_id,
                    published_at=m_pub,
                    lang=m.lang,
                    source_slug=m.source_slug,
                    title=m.title,
                    lead_excerpt=m.lead_excerpt,
                    clean_content=m.clean_content,
                    event_embedding=_decode_b64_embedding(m.event_embedding_b64),
                    entities=m_ents,
                    relevant_entities=rel_ents,
                    simhash=compute_text_simhash(m.clean_content),
                    locked_tier=None,
                    cluster_id=m.cluster_id,
                    clustering_verified=(m.cluster_id is not None and m.chunk_count > 0),
                )
            )

        dec_map, diag_map = score_cluster_detailed(candidates, settings)
        dec = dec_map[target.article_id]
        predictions.append(
            Prediction(
                article_id=target.article_id,
                retention_tier=dec.retention_tier,  # type: ignore[arg-type]
                published_at=target_pub,
                retain_until=dec.retain_until,
            )
        )
        diagnostics_out[str(target.article_id)] = {
            **diag_map.get(target.article_id, {}),
            "decision_reasons": list(dec.decision_reasons),
            "importance_score": dec.importance_score,
            "retention_tier": dec.retention_tier,
            "score_breakdown": dict(dec.score_breakdown),
            "decision_clock_utc": decision_t.isoformat(),
        }

    report = Report(
        policy_version=policy_version,
        config_hash=config_hash,
        snapshot_sha256=snapshot.sha256,
        items=predictions,
    )
    return report, diagnostics_out


def _calibration_rank_key(entry: dict[str, Any]) -> tuple[float, float, float, int, int, int]:
    """Exact Section 5.1.1 tie-breaking order for passing calibration configs."""
    ev = entry["evaluation"]
    vss_rec = float(ev["single_source"]["valuable_single_source"]["ratio"] or 0.0)
    hv_rec = float(ev["overall"]["high_value_recall"] or 0.0)
    prec = float(ev["overall"]["precision_gt_7d"] or 0.0)
    extra_days = int(ev["storage_impact"]["extra_retained_days"])
    return (
        vss_rec,
        hv_rec,
        prec,
        -extra_days,
        int(entry["high_value_threshold"]),
        int(entry["important_threshold"]),
    )


def run_calibration_grid(
    snapshot: SnapshotFile,
    labels: list[Label],
    sidecar: dict[UUID, SidecarMetaRow],
    *,
    v2_policy_version: str = V2_DEFAULT_POLICY_VERSION,
) -> dict[str, Any]:
    """Run v1 baseline + exact 9 v2 threshold pairs on the 120-article calibration split."""
    cal_ids = {r.article_id for r in labels if r.split == "calibration"}
    snap_pub = {a.article_id: ensure_utc(a.published_at) for a in snapshot.articles}

    v1_report, _ = replay_snapshot(
        snapshot,
        policy_version="v1",
        target_article_ids=cal_ids,
    )
    v1_eval = evaluate(
        labels,
        v1_report,
        "calibration",
        sidecar=sidecar,
        snapshot_sha256=snapshot.sha256,
        snapshot_published=snap_pub,
    )

    runs: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []
    for imp_th in GRID_IMPORTANT_THRESHOLDS:
        for high_th in GRID_HIGH_VALUE_THRESHOLDS:
            rep, _ = replay_snapshot(
                snapshot,
                policy_version=v2_policy_version,
                single_source_important_threshold=imp_th,
                single_source_high_value_threshold=high_th,
                target_article_ids=cal_ids,
            )
            ev = evaluate(
                labels,
                rep,
                "calibration",
                sidecar=sidecar,
                snapshot_sha256=snapshot.sha256,
                snapshot_published=snap_pub,
                baseline_report=v1_report,
            )
            all_passed = all(ev["gates"].values())
            entry = {
                "policy_version": v2_policy_version,
                "config_hash": rep.config_hash,
                "important_threshold": imp_th,
                "high_value_threshold": high_th,
                "all_gates_passed": all_passed,
                "evaluation": ev,
            }
            runs.append(entry)
            if all_passed:
                passing.append(entry)

    winner = max(passing, key=_calibration_rank_key) if passing else None
    return {
        "status": "M2_SELECTED" if winner is not None else "M2_FAILED",
        "snapshot_id": snapshot.snapshot_id,
        "snapshot_sha256": snapshot.sha256,
        "v1_baseline": {
            "policy_version": "v1",
            "config_hash": v1_report.config_hash,
            "evaluation": v1_eval,
        },
        "total_grid_configs": len(runs),
        "passing_count": len(passing),
        "selected_config": (
            {
                "policy_version": winner["policy_version"],
                "config_hash": winner["config_hash"],
                "important_threshold": winner["important_threshold"],
                "high_value_threshold": winner["high_value_threshold"],
            }
            if winner is not None
            else None
        ),
        "grid_runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--policy-version", default=V2_DEFAULT_POLICY_VERSION)
    parser.add_argument("--imp-threshold", type=int, default=60)
    parser.add_argument("--high-threshold", type=int, default=80)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-search", action="store_true")
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--sidecar", type=Path, default=None)
    args = parser.parse_args()

    snap = load_snapshot(args.snapshot)
    if args.grid_search:
        if args.labels is None or args.sidecar is None:
            raise SystemExit("--grid-search requires --labels and --sidecar")
        labels = load_labels(args.labels)
        sidecar_map, _ = load_sidecar(args.sidecar, labels)
        grid_res = run_calibration_grid(
            snap, labels, sidecar_map, v2_policy_version=args.policy_version
        )
        args.out.write_text(json.dumps(grid_res, indent=2), encoding="utf-8")
        return 0 if grid_res["status"] == "M2_SELECTED" else 1

    target_ids: set[UUID] | None = None
    if args.labels is not None:
        target_ids = {r.article_id for r in load_labels(args.labels)}
    report, _ = replay_snapshot(
        snap,
        policy_version=args.policy_version,
        single_source_important_threshold=args.imp_threshold,
        single_source_high_value_threshold=args.high_threshold,
        target_article_ids=target_ids,
    )
    args.out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
