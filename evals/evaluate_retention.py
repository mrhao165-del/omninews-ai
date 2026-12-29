"""Evaluate a frozen retention report against human annotations, offline (Spec 10 M3 7-gate)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, ValidationError

GROUPS: dict[str, int] = {
    "major_multisource": 50,
    "deep_analysis": 40,
    "ordinary": 40,
    "duplicate": 40,
    "valuable_single_source": 30,
}
CELL_QUOTAS: dict[tuple[str, str, str], int] = {
    (split, category, lang): (size * 3 // 5 if split == "calibration" else size * 2 // 5) // 2
    for category, size in GROUPS.items()
    for split in ("calibration", "validation")
    for lang in ("vi", "en")
}
TIERS: tuple[str, str, str] = ("standard", "important", "high_value")
TIER_DAYS: dict[str, int] = {"standard": 7, "important": 14, "high_value": 30}
_Z_95 = 1.959963984540054

Split = Literal["calibration", "validation"]
Tier = Literal["standard", "important", "high_value"]


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    split: Split
    category: str
    lang: Literal["vi", "en"]
    article_id: UUID
    url: HttpUrl
    cluster_id: str = Field(min_length=1)
    expected_tier: Tier
    reviewer: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class SidecarMetaRow(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    article_id: UUID
    event_group_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    is_single_source: bool
    is_standalone: bool
    published_at: AwareDatetime | None = None
    text_bytes: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)


class SidecarMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    snapshot_sha256: str | None = None
    items: list[SidecarMetaRow]


class Prediction(BaseModel):
    article_id: UUID
    retention_tier: Tier | Literal["pending_review"]
    published_at: AwareDatetime
    retain_until: AwareDatetime | None


class Report(BaseModel):
    policy_version: str = Field(min_length=1)
    config_hash: str | None = None
    snapshot_sha256: str | None = None
    items: list[Prediction]


def wilson_ci_95(hits: int, total: int) -> list[float] | None:
    """Compute exact 95% Wilson score interval [low, high] for a binomial proportion."""
    if total <= 0:
        return None
    p = hits / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _rate_block(hits: int, total: int) -> dict[str, Any]:
    return {
        "numerator": hits,
        "denominator": total,
        "ratio": (hits / total) if total > 0 else None,
        "wilson_95_ci": wilson_ci_95(hits, total),
    }


def write_template(path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(Label.model_fields), lineterminator="\n")
        writer.writeheader()
        for category, size in GROUPS.items():
            for i in range(size):
                writer.writerow(
                    {
                        "split": "calibration" if i < size * 3 // 5 else "validation",
                        "category": category,
                        "lang": "vi" if i % 2 == 0 else "en",
                    }
                )


def load_labels(path: Path) -> list[Label]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        labels = [Label.model_validate(row) for row in csv.DictReader(stream)]
    if Counter(row.category for row in labels) != GROUPS:
        raise ValueError("Incorrect category quotas")
    if len({row.article_id for row in labels}) != len(labels):
        raise ValueError("Repeated article_id")
    if len({str(row.url).split("#")[0].rstrip("/") for row in labels}) != len(labels):
        raise ValueError("Repeated article URL")

    # Enforce exact per-(split, category, lang) cell quotas (Spec 10 Section 4.1 & 5.1)
    cell_counts = Counter((row.split, row.category, row.lang) for row in labels)
    if dict(cell_counts) != CELL_QUOTAS:
        raise ValueError("Incorrect per-cell (split, category, lang) quotas")

    clusters: dict[str, Split] = {}
    for row in labels:
        if clusters.setdefault(row.cluster_id, row.split) != row.split:
            raise ValueError("Cluster overlaps calibration and validation")
        if row.category == "duplicate" and row.expected_tier != "standard":
            raise ValueError("Duplicate must be a negative example")
        if row.category == "valuable_single_source" and row.expected_tier == "standard":
            raise ValueError("Valuable single source must be a positive example")

    for split, size in (("calibration", 120), ("validation", 80)):
        rows = [row for row in labels if row.split == split]
        if Counter(row.lang for row in rows) != {"vi": size // 2, "en": size // 2}:
            raise ValueError(f"Incorrect split or language balance in {split}")
        if {row.category for row in rows} != GROUPS.keys():
            raise ValueError(f"Missing category in {split}")
        if not any(row.expected_tier == "high_value" for row in rows):
            raise ValueError(f"No high_value labels in {split}")
    return labels


def load_sidecar(path: Path, labels: list[Label]) -> tuple[dict[UUID, SidecarMetaRow], str | None]:
    """Load and validate UUID sidecar metadata enforcing single-source quotas & group isolation."""
    meta = SidecarMetadata.model_validate_json(path.read_bytes())
    by_id: dict[UUID, SidecarMetaRow] = {}
    for item in meta.items:
        if item.article_id in by_id:
            raise ValueError(f"Duplicate article_id in sidecar: {item.article_id}")
        by_id[item.article_id] = item

    label_ids = {r.article_id for r in labels}
    if set(by_id.keys()) != label_ids:
        raise ValueError("Sidecar article_id set does not match labels.csv exactly")

    # Prevent event_group_id leakage across calibration/validation splits
    event_groups: dict[str, Split] = {}
    for row in labels:
        entry = by_id[row.article_id]
        if event_groups.setdefault(entry.event_group_id, row.split) != row.split:
            raise ValueError(f"Event group '{entry.event_group_id}' overlaps splits")
        if row.category == "valuable_single_source" and not entry.is_single_source:
            raise ValueError(
                f"valuable_single_source row {row.article_id} must have is_single_source=true"
            )

    # Enforce Spec 10 Section 4.1 supplemental single-source and 30-day quotas
    for split in ("calibration", "validation"):
        s_rows = [r for r in labels if r.split == split]
        hv_count = sum(r.expected_tier == "high_value" for r in s_rows)
        if hv_count < 10:
            raise ValueError(f"Split '{split}' needs >= 10 high_value labels, got {hv_count}")

        ord_ss_vi = sum(
            r.category == "ordinary"
            and r.lang == "vi"
            and r.expected_tier == "standard"
            and by_id[r.article_id].is_single_source
            for r in s_rows
        )
        ord_ss_en = sum(
            r.category == "ordinary"
            and r.lang == "en"
            and r.expected_tier == "standard"
            and by_id[r.article_id].is_single_source
            for r in s_rows
        )
        req_per_lang = 9 if split == "calibration" else 6
        if ord_ss_vi < req_per_lang or ord_ss_en < req_per_lang:
            raise ValueError(
                f"Split '{split}' ordinary single-source negatives insufficient "
                f"(vi={ord_ss_vi}, en={ord_ss_en}, required>={req_per_lang} each)"
            )

    val_vss = [
        r for r in labels if r.split == "validation" and r.category == "valuable_single_source"
    ]
    standalone_cnt = sum(by_id[r.article_id].is_standalone for r in val_vss)
    vss_30d_cnt = sum(r.expected_tier == "high_value" for r in val_vss)
    if standalone_cnt < 8:
        raise ValueError(
            "Validation valuable_single_source needs >= 8 standalone articles, "
            f"got {standalone_cnt}"
        )
    if vss_30d_cnt < 4:
        raise ValueError(
            f"Validation valuable_single_source needs >= 4 high_value (30d), got {vss_30d_cnt}"
        )

    return by_id, meta.snapshot_sha256


def metrics(rows: list[Label], predictions: dict[UUID, Prediction]) -> dict[str, Any]:
    expected = {r.article_id for r in rows if r.expected_tier != "standard"}
    retained = {
        r.article_id for r in rows if predictions[r.article_id].retention_tier != "standard"
    }
    high = {r.article_id for r in rows if r.expected_tier == "high_value"}
    high_hits = sum(predictions[key].retention_tier == "high_value" for key in high)
    duplicates = {r.article_id for r in rows if r.category == "duplicate"}
    dup_false = len(duplicates & retained)
    hits = len(expected & retained)
    return {
        "count": len(rows),
        "expected_extended": len(expected),
        "predicted_extended": len(retained),
        "true_positive": hits,
        "high_value_count": len(high),
        "high_value_hits": high_hits,
        "duplicate_count": len(duplicates),
        "duplicate_false_count": dup_false,
        "recall_gt_7d": hits / len(expected) if expected else None,
        "recall_gt_7d_ci95": wilson_ci_95(hits, len(expected)),
        "precision_gt_7d": hits / len(retained) if retained else None,
        "precision_gt_7d_ci95": wilson_ci_95(hits, len(retained)),
        "high_value_recall": high_hits / len(high) if high else None,
        "high_value_recall_ci95": wilson_ci_95(high_hits, len(high)),
        "duplicate_false_retention": dup_false / len(duplicates) if duplicates else None,
        "duplicate_false_retention_ci95": wilson_ci_95(dup_false, len(duplicates)),
    }


def _confusion_matrix(
    rows: list[Label], predictions: dict[UUID, Prediction]
) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {exp: {pred: 0 for pred in TIERS} for exp in TIERS}
    for row in rows:
        pred_tier = predictions[row.article_id].retention_tier
        if pred_tier in matrix[row.expected_tier]:
            matrix[row.expected_tier][pred_tier] += 1
    return matrix


def _baseline_diff(
    rows: list[Label],
    predictions: dict[UUID, Prediction],
    baseline: Report,
) -> dict[str, Any]:
    base_map = {p.article_id: p for p in baseline.items}
    upgraded: list[dict[str, str]] = []
    downgraded: list[dict[str, str]] = []
    tier_rank = {"standard": 0, "important": 1, "high_value": 2}
    for row in rows:
        b = base_map.get(row.article_id)
        if b is None:
            continue
        cur = predictions[row.article_id]
        if b.retention_tier == cur.retention_tier:
            continue
        item = {
            "article_id": str(row.article_id),
            "category": row.category,
            "lang": row.lang,
            "expected_tier": row.expected_tier,
            "baseline_tier": b.retention_tier,
            "candidate_tier": cur.retention_tier,
        }
        if tier_rank.get(cur.retention_tier, -1) > tier_rank.get(b.retention_tier, -1):
            upgraded.append(item)
        else:
            downgraded.append(item)
    multisource_downgrades = [d for d in downgraded if d["category"] == "major_multisource"]
    return {
        "baseline_policy_version": baseline.policy_version,
        "upgraded_count": len(upgraded),
        "downgraded_count": len(downgraded),
        "multisource_downgrades": multisource_downgrades,
        "upgraded": upgraded,
        "downgraded": downgraded,
    }


def evaluate(
    labels: list[Label],
    report: Report,
    split: Split,
    *,
    sidecar: dict[UUID, SidecarMetaRow] | None = None,
    snapshot_sha256: str | None = None,
    snapshot_published: dict[UUID, datetime] | None = None,
    baseline_report: Report | None = None,
) -> dict[str, Any]:
    predictions = {p.article_id: p for p in report.items}
    if len(predictions) != len(report.items):
        raise ValueError("Duplicate prediction")

    if split == "validation" and sidecar is None:
        raise ValueError(
            "Sidecar single-source metadata is required for M3 validation (Spec 10 Section 5.1/5.2)"
        )
    if snapshot_sha256 and report.snapshot_sha256 and snapshot_sha256 != report.snapshot_sha256:
        raise ValueError("Report snapshot_sha256 does not match locked snapshot hash")

    rows = [r for r in labels if r.split == split]
    for row in rows:
        prediction = predictions.get(row.article_id)
        if prediction is None or prediction.retention_tier == "pending_review":
            raise ValueError(f"Missing or unresolved prediction for {row.article_id}")
        days = TIER_DAYS[prediction.retention_tier]
        if prediction.retain_until != prediction.published_at + timedelta(days=days):
            raise ValueError(f"Tier disagrees with 7/14/30-day deadline for {row.article_id}")
        if snapshot_published is not None:
            snap_dt = snapshot_published.get(row.article_id)
            if snap_dt is None or prediction.published_at != snap_dt:
                raise ValueError(f"published_at disagrees with snapshot for {row.article_id}")
        elif sidecar is not None and sidecar[row.article_id].published_at is not None:
            if prediction.published_at != sidecar[row.article_id].published_at:
                raise ValueError(f"published_at disagrees with sidecar for {row.article_id}")

    overall = metrics(rows, predictions)

    # --- 3 new single-source metrics (Spec 10 Section 5.2) ---
    vss_rows = [r for r in rows if r.category == "valuable_single_source"]
    vss_hits = sum(predictions[r.article_id].retention_tier != "standard" for r in vss_rows)
    vss_vi = [r for r in vss_rows if r.lang == "vi"]
    vss_en = [r for r in vss_rows if r.lang == "en"]
    vss_vi_hits = sum(predictions[r.article_id].retention_tier != "standard" for r in vss_vi)
    vss_en_hits = sum(predictions[r.article_id].retention_tier != "standard" for r in vss_en)

    if sidecar is not None:
        ss_30d_rows = [
            r
            for r in rows
            if sidecar[r.article_id].is_single_source and r.expected_tier == "high_value"
        ]
        ord_ss_neg_rows = [
            r
            for r in rows
            if r.category == "ordinary"
            and r.expected_tier == "standard"
            and sidecar[r.article_id].is_single_source
        ]
    else:
        ss_30d_rows = [r for r in vss_rows if r.expected_tier == "high_value"]
        ord_ss_neg_rows = []

    ss_30d_hits = sum(predictions[r.article_id].retention_tier == "high_value" for r in ss_30d_rows)
    ord_ss_false = sum(
        predictions[r.article_id].retention_tier != "standard" for r in ord_ss_neg_rows
    )
    ord_ss_vi = [r for r in ord_ss_neg_rows if r.lang == "vi"]
    ord_ss_en = [r for r in ord_ss_neg_rows if r.lang == "en"]
    ord_ss_vi_false = sum(predictions[r.article_id].retention_tier != "standard" for r in ord_ss_vi)
    ord_ss_en_false = sum(predictions[r.article_id].retention_tier != "standard" for r in ord_ss_en)

    vss_recall = (vss_hits / len(vss_rows)) if vss_rows else None
    ss_30d_recall = (ss_30d_hits / len(ss_30d_rows)) if ss_30d_rows else None
    ord_ss_false_rate = (ord_ss_false / len(ord_ss_neg_rows)) if ord_ss_neg_rows else None

    if split == "validation":
        if not vss_rows or not ss_30d_rows or not ord_ss_neg_rows:
            raise ValueError("Zero denominator in required single-source M3 validation metric")
        if overall["expected_extended"] == 0 or overall["high_value_count"] == 0:
            raise ValueError("Zero denominator in required overall M3 validation metric")
        if overall["duplicate_count"] == 0:
            raise ValueError("Zero denominator in required duplicate M3 validation metric")

    gates: dict[str, bool] = {
        "recall_gt_7d": overall["recall_gt_7d"] is not None and overall["recall_gt_7d"] >= 0.90,
        "precision_gt_7d": (
            overall["precision_gt_7d"] is not None and overall["precision_gt_7d"] >= 0.80
        ),
        "high_value_recall": (
            overall["high_value_recall"] is not None and overall["high_value_recall"] >= 0.95
        ),
        "duplicate_false_retention": (
            overall["duplicate_false_retention"] is not None
            and overall["duplicate_false_retention"] <= 0.10
        ),
        "valuable_single_source_recall": vss_recall is not None and vss_recall >= 0.90,
        "single_source_high_value_recall": (
            ss_30d_recall is not None and ss_30d_hits == len(ss_30d_rows)
        ),
        "ordinary_single_source_false_retention": (
            ord_ss_false_rate is not None and ord_ss_false_rate <= 0.10
        ),
    }

    extra_days = sum(TIER_DAYS[predictions[r.article_id].retention_tier] - 7 for r in rows)
    est_text_bytes = 0
    est_vector_bytes = 0
    if sidecar is not None:
        for r in rows:
            if predictions[r.article_id].retention_tier != "standard":
                est_text_bytes += sidecar[r.article_id].text_bytes
                est_vector_bytes += sidecar[r.article_id].chunk_count * 4096

    result: dict[str, Any] = {
        "status": ("PASS" if all(gates.values()) else "FAIL")
        if split == "validation"
        else "CALIBRATION",
        "policy_version": report.policy_version,
        "config_hash": report.config_hash,
        "split": split,
        "gates": gates,
        "overall": overall,
        "single_source": {
            "valuable_single_source": _rate_block(vss_hits, len(vss_rows)),
            "valuable_single_source_vi": _rate_block(vss_vi_hits, len(vss_vi)),
            "valuable_single_source_en": _rate_block(vss_en_hits, len(vss_en)),
            "single_source_high_value": _rate_block(ss_30d_hits, len(ss_30d_rows)),
            "ordinary_single_source_false_retention": _rate_block(
                ord_ss_false, len(ord_ss_neg_rows)
            ),
            "ordinary_single_source_false_retention_vi": _rate_block(
                ord_ss_vi_false, len(ord_ss_vi)
            ),
            "ordinary_single_source_false_retention_en": _rate_block(
                ord_ss_en_false, len(ord_ss_en)
            ),
        },
        "confusion_matrix_3x3": _confusion_matrix(rows, predictions),
        "storage_impact": {
            "extra_retained_days": extra_days,
            "estimated_extended_text_bytes": est_text_bytes,
            "estimated_extended_dense_bytes": est_vector_bytes,
        },
        "by_language": {
            lang: metrics([r for r in rows if r.lang == lang], predictions) for lang in ("vi", "en")
        },
        "by_category": {
            group: metrics([r for r in rows if r.category == group], predictions)
            for group in GROUPS
        },
    }
    if baseline_report is not None:
        result["baseline_diff"] = _baseline_diff(rows, predictions, baseline_report)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--split", choices=("calibration", "validation"), required=True)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--baseline-report", type=Path, default=None)
    args = parser.parse_args()
    try:
        labels = load_labels(args.labels)
        report = Report.model_validate_json(args.report.read_bytes())

        sidecar_path = args.sidecar
        if sidecar_path is None:
            auto_sidecar = args.labels.with_suffix(".meta.json")
            if auto_sidecar.is_file():
                sidecar_path = auto_sidecar

        sidecar_map: dict[UUID, SidecarMetaRow] | None = None
        snap_sha: str | None = None
        if sidecar_path is not None:
            sidecar_map, snap_sha = load_sidecar(sidecar_path, labels)

        snap_pub: dict[UUID, datetime] | None = None
        if args.snapshot is not None:
            raw_snap = json.loads(args.snapshot.read_text(encoding="utf-8"))
            snap_sha = raw_snap.get("sha256") or snap_sha
            snap_pub = {
                UUID(str(a["article_id"])): datetime.fromisoformat(
                    str(a["published_at"]).replace("Z", "+00:00")
                )
                for a in raw_snap.get("articles", [])
            }

        baseline = (
            Report.model_validate_json(args.baseline_report.read_bytes())
            if args.baseline_report is not None
            else None
        )
        result = evaluate(
            labels,
            report,
            args.split,
            sidecar=sidecar_map,
            snapshot_sha256=snap_sha,
            snapshot_published=snap_pub,
            baseline_report=baseline,
        )
    except (ValueError, OSError, csv.Error) as exc:
        reason = str(exc)
        if isinstance(exc, ValidationError):
            first = exc.errors(include_input=False)[0]
            reason = f"{first['loc']}: {first['msg']}"
        print(json.dumps({"status": "BLOCKED", "reason": reason}))
        return 2
    print(json.dumps(result, indent=2))
    return int(result["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
