"""Evaluate a frozen retention report against human annotations, offline."""

import argparse
import csv
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, ValidationError

GROUPS = {
    "major_multisource": 50,
    "deep_analysis": 40,
    "ordinary": 40,
    "duplicate": 40,
    "valuable_single_source": 30,
}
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


class Prediction(BaseModel):
    article_id: UUID
    retention_tier: Tier | Literal["pending_review"]
    published_at: AwareDatetime
    retain_until: AwareDatetime | None


class Report(BaseModel):
    policy_version: str = Field(min_length=1)
    items: list[Prediction]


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


def metrics(rows: list[Label], predictions: dict[UUID, Prediction]) -> dict[str, float | None]:
    expected = {r.article_id for r in rows if r.expected_tier != "standard"}
    retained = {
        r.article_id for r in rows if predictions[r.article_id].retention_tier != "standard"
    }
    high = {r.article_id for r in rows if r.expected_tier == "high_value"}
    high_hits = sum(predictions[key].retention_tier == "high_value" for key in high)
    duplicates = {r.article_id for r in rows if r.category == "duplicate"}
    hits = len(expected & retained)
    return {
        "count": len(rows),
        "expected_extended": len(expected),
        "predicted_extended": len(retained),
        "true_positive": hits,
        "high_value_count": len(high),
        "duplicate_count": len(duplicates),
        "recall_gt_7d": hits / len(expected) if expected else None,
        "precision_gt_7d": hits / len(retained) if retained else None,
        "high_value_recall": high_hits / len(high) if high else None,
        "duplicate_false_retention": len(duplicates & retained) / len(duplicates)
        if duplicates
        else None,
    }


def evaluate(labels: list[Label], report: Report, split: Split) -> dict[str, object]:
    predictions = {p.article_id: p for p in report.items}
    if len(predictions) != len(report.items):
        raise ValueError("Duplicate prediction")
    rows = [r for r in labels if r.split == split]
    for row in rows:
        prediction = predictions.get(row.article_id)
        if prediction is None or prediction.retention_tier == "pending_review":
            raise ValueError(f"Missing or unresolved prediction for {row.article_id}")
        days = {"standard": 7, "important": 14, "high_value": 30}[prediction.retention_tier]
        if prediction.retain_until != prediction.published_at + timedelta(days=days):
            raise ValueError(f"Tier disagrees with 7/14/30-day deadline for {row.article_id}")
    overall = metrics(rows, predictions)
    gates = {}
    for key, threshold in (
        ("recall_gt_7d", 0.90),
        ("precision_gt_7d", 0.80),
        ("high_value_recall", 0.95),
        ("duplicate_false_retention", 0.10),
    ):
        value = overall[key]
        gates[key] = value is not None and (
            value <= threshold if key == "duplicate_false_retention" else value >= threshold
        )
    return {
        "status": ("PASS" if all(gates.values()) else "FAIL")
        if split == "validation"
        else "CALIBRATION",
        "policy_version": report.policy_version,
        "split": split,
        "gates": gates,
        "overall": overall,
        "by_language": {
            lang: metrics([r for r in rows if r.lang == lang], predictions) for lang in ("vi", "en")
        },
        "by_category": {
            group: metrics([r for r in rows if r.category == group], predictions)
            for group in GROUPS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--split", choices=("calibration", "validation"), required=True)
    args = parser.parse_args()
    try:
        labels = load_labels(args.labels)
        report = Report.model_validate_json(args.report.read_bytes())
        result = evaluate(labels, report, args.split)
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
