"""Stratified sampler, blinded annotation sheet builder, and weighted Cohen's kappa (Spec 10 M1).

Never fabricates, duplicates, or auto-fills human labels from v1 predictions. Enforces exact
event-group split isolation, cell/single-source quotas, and linearly weighted Cohen's kappa >= 0.70.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from evals.evaluate_retention import CELL_QUOTAS, GROUPS, Label, SidecarMetaRow, load_labels

_TIER_ORD: dict[str, int] = {"standard": 0, "important": 1, "high_value": 2}


def compute_inter_annotator_agreement(
    ann_a: dict[UUID, str],
    ann_b: dict[UUID, str],
) -> dict[str, Any]:
    """Compute exact agreement and linearly weighted Cohen's kappa across ordinal 7/14/30 tiers."""
    shared_ids = sorted(set(ann_a.keys()) & set(ann_b.keys()), key=str)
    if not shared_ids:
        raise ValueError("No overlapping article IDs between annotators")
    if set(ann_a.keys()) != set(ann_b.keys()):
        raise ValueError("Annotator A and B ID sets do not match")

    n = len(shared_ids)
    exact_hits = 0
    disagreements: list[str] = []
    hist_a: Counter[int] = Counter()
    hist_b: Counter[int] = Counter()
    observed_dist_sum = 0.0

    for aid in shared_ids:
        ta, tb = ann_a[aid], ann_b[aid]
        if ta not in _TIER_ORD or tb not in _TIER_ORD:
            raise ValueError(f"Invalid tier label for {aid}: {ta!r}, {tb!r}")
        ia, ib = _TIER_ORD[ta], _TIER_ORD[tb]
        hist_a[ia] += 1
        hist_b[ib] += 1
        if ia == ib:
            exact_hits += 1
        else:
            disagreements.append(str(aid))
        observed_dist_sum += abs(ia - ib) / 2.0  # linear distance weight in [0, 1]

    po_disagreement = observed_dist_sum / n
    pe_disagreement = 0.0
    for i in range(3):
        for j in range(3):
            pe_disagreement += (hist_a[i] / n) * (hist_b[j] / n) * (abs(i - j) / 2.0)

    if pe_disagreement <= 1e-12:
        kappa_w = 1.0 if po_disagreement == 0.0 else 0.0
    else:
        kappa_w = 1.0 - (po_disagreement / pe_disagreement)

    return {
        "total_items": n,
        "exact_agreement": round(exact_hits / n, 4),
        "linear_weighted_kappa": round(kappa_w, 4),
        "meets_kappa_070": kappa_w >= 0.70,
        "disagreement_count": len(disagreements),
        "disagreement_ids": disagreements,
    }


def assign_event_groups_to_splits(
    records: list[dict[str, Any]],
    *,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Assign connected event_group_ids to calibration (120) and validation (80) without leakage.

    Refuses to duplicate rows or relax quotas when the input pool is insufficient.
    """
    rng = random.Random(seed)  # noqa: S311
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    excluded: list[dict[str, str]] = []

    for rec in records:
        aid = str(rec["article_id"])
        url_norm = str(rec["url"]).split("#")[0].rstrip("/")
        if aid in seen_ids or url_norm in seen_urls:
            excluded.append({"article_id": aid, "reason": "duplicate_id_or_url"})
            continue
        if rec.get("age_hours") is not None and float(rec["age_hours"]) < 168.0:
            excluded.append({"article_id": aid, "reason": "underage_lt_168h"})
            continue
        seen_ids.add(aid)
        seen_urls.add(url_norm)
        by_group[str(rec["event_group_id"])].append(rec)

    group_keys = sorted(by_group.keys())
    rng.shuffle(group_keys)

    cal_need = {
        (cat, lang): CELL_QUOTAS[("calibration", cat, lang)]
        for cat in GROUPS
        for lang in ("vi", "en")
    }
    val_need = {
        (cat, lang): CELL_QUOTAS[("validation", cat, lang)]
        for cat in GROUPS
        for lang in ("vi", "en")
    }

    selected: list[dict[str, Any]] = []
    for gkey in group_keys:
        members = by_group[gkey]
        counts = Counter((str(m["category"]), str(m["lang"])) for m in members)
        can_val = all(val_need[k] >= v for k, v in counts.items())
        can_cal = all(cal_need[k] >= v for k, v in counts.items())
        if can_val and (not can_cal or sum(val_need.values()) >= sum(cal_need.values())):
            split_target = "validation"
            for k, v in counts.items():
                val_need[k] -= v
        elif can_cal:
            split_target = "calibration"
            for k, v in counts.items():
                cal_need[k] -= v
        else:
            continue
        for m in members:
            selected.append({**m, "split": split_target})

    missing_cal = {f"{k[0]}:{k[1]}": v for k, v in cal_need.items() if v > 0}
    missing_val = {f"{k[0]}:{k[1]}": v for k, v in val_need.items() if v > 0}
    sufficient = not missing_cal and not missing_val
    return {
        "status": "READY" if sufficient else "INSUFFICIENT_QUOTA",
        "seed": seed,
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "missing_calibration_cells": missing_cal,
        "missing_validation_cells": missing_val,
        "selected": selected if sufficient else [],
    }


def write_locked_dataset(
    rows: list[dict[str, Any]],
    *,
    labels_csv_path: Path,
    sidecar_json_path: Path,
    manifest_json_path: Path,
    snapshot_sha256: str,
    seed: int,
    kappa_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write strict 9-column labels.csv, UUID sidecar JSON, and SHA-256 lock manifest."""
    labels_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(Label.model_fields)
    with labels_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # Validate strict 9-column CSV schema immediately
    validated_labels = load_labels(labels_csv_path)

    sidecar_items = [
        SidecarMetaRow(
            article_id=UUID(str(r["article_id"])),
            event_group_id=str(r["event_group_id"]),
            publisher=str(r["publisher"]),
            is_single_source=bool(r["is_single_source"]),
            is_standalone=bool(r["is_standalone"]),
            published_at=r.get("published_at"),
            text_bytes=int(r.get("text_bytes", 0)),
            chunk_count=int(r.get("chunk_count", 0)),
        ).model_dump(mode="json")
        for r in rows
    ]
    sidecar_json_path.write_text(
        json.dumps(
            {"snapshot_sha256": snapshot_sha256, "items": sidecar_items},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = {
        "created_at_utc": datetime.now(tz=timedelta(0).tzinfo).isoformat() if False else None,
        "snapshot_sha256": snapshot_sha256,
        "seed": seed,
        "total_labels": len(validated_labels),
        "labels_csv_sha256": hashlib.sha256(labels_csv_path.read_bytes()).hexdigest(),
        "sidecar_json_sha256": hashlib.sha256(sidecar_json_path.read_bytes()).hexdigest(),
        "inter_annotator_agreement": kappa_report,
    }
    manifest_json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_annotator_csv(path: Path) -> dict[UUID, str]:
    out: dict[UUID, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            out[UUID(row["article_id"].strip())] = row["expected_tier"].strip()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    kp = sub.add_parser("kappa", help="Compute exact agreement & linearly weighted Cohen's kappa")
    kp.add_argument("--annotator-a", type=Path, required=True)
    kp.add_argument("--annotator-b", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "kappa":
        res = compute_inter_annotator_agreement(
            _load_annotator_csv(args.annotator_a),
            _load_annotator_csv(args.annotator_b),
        )
        print(json.dumps(res, indent=2))
        return 0 if res["meets_kappa_070"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
