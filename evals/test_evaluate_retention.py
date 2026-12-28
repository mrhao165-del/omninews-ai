"""Synthetic test cases exercise gates only. Never use as labeled evidence."""
# ruff: noqa: S101

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest

from evals.evaluate_retention import (
    Label,
    Prediction,
    Report,
    evaluate,
    load_labels,
    write_template,
)


def predict(row: Label) -> Prediction:
    published = datetime(2026, 1, 1, tzinfo=UTC)
    days = {"standard": 7, "important": 14, "high_value": 30}[row.expected_tier]
    return Prediction(
        article_id=row.article_id,
        retention_tier=row.expected_tier,
        published_at=published,
        retain_until=published + timedelta(days=days),
    )


def synthetic(path: Path, *, overlap: bool = False) -> list[Label]:
    write_template(path)
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(Label.model_fields))
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow(
                {
                    **row,
                    "article_id": str(UUID(int=i + 1)),
                    "cluster_id": "same" if overlap else str(i),
                    "url": f"https://example.invalid/{i}",
                    "expected_tier": {
                        "major_multisource": "high_value",
                        "ordinary": "standard",
                        "duplicate": "standard",
                    }.get(row["category"], "important"),
                    "reviewer": "fixture",
                    "rationale": "test only",
                }
            )
    return load_labels(path)


def test_empty_template_and_contamination_block(tmp_path: Path) -> None:
    path = tmp_path / "blank.csv"
    write_template(path)
    with pytest.raises(ValueError):
        load_labels(path)
    with pytest.raises(ValueError, match="overlaps"):
        synthetic(tmp_path / "overlap.csv", overlap=True)


def test_strict_join(tmp_path: Path) -> None:
    rows = synthetic(tmp_path / "labels.csv")
    report = Report(policy_version="fixture", items=[])
    with pytest.raises(ValueError, match="Missing"):
        evaluate(rows, report, "validation")
    report.items = [predict(r) for r in rows]
    report.items[-1].retain_until = None
    with pytest.raises(ValueError, match="deadline"):
        evaluate(rows, report, "validation")
    report.items[-1].retention_tier = "pending_review"
    with pytest.raises(ValueError, match="unresolved"):
        evaluate(rows, report, "validation")
    report.items.append(report.items[0])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(rows, report, "validation")


def test_validation_gates(tmp_path: Path) -> None:
    rows = synthetic(tmp_path / "labels.csv")
    report = Report(
        policy_version="test",
        items=[predict(r) for r in rows],
    )
    assert evaluate(rows, report, "calibration")["status"] == "CALIBRATION"
    assert evaluate(rows, report, "validation")["status"] == "PASS"
    by_group = {
        group: [
            item
            for r, item in zip(rows, report.items, strict=True)
            if r.category == group and r.split == "validation"
        ]
        for group in {r.category for r in rows}
    }
    high = by_group["major_multisource"]
    high[0].retention_tier = "important"
    high[0].retain_until = high[0].published_at + timedelta(days=14)
    assert evaluate(rows, report, "validation")["status"] == "PASS"  # 19/20
    high[1].retention_tier = "important"
    high[1].retain_until = high[1].published_at + timedelta(days=14)
    assert evaluate(rows, report, "validation")["status"] == "FAIL"
    for item in high:
        item.retention_tier = "high_value"
        item.retain_until = item.published_at + timedelta(days=30)
    for item in by_group["duplicate"][:2]:
        item.retention_tier = "important"
        item.retain_until = item.published_at + timedelta(days=14)
    assert evaluate(rows, report, "validation")["status"] == "FAIL"  # 2/16
    for item in report.items:
        item.retention_tier = "standard"
        item.retain_until = item.published_at + timedelta(days=7)
    empty = evaluate(rows, report, "validation")
    assert empty["gates"] == {
        "recall_gt_7d": False,
        "precision_gt_7d": False,
        "high_value_recall": False,
        "duplicate_false_retention": True,
    }
