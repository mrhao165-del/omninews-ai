"""Synthetic tests for 7-gate evaluator, replay, grid, and kappa (never labeled evidence)."""
# ruff: noqa: S101

from __future__ import annotations

import base64
import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

from evals.evaluate_retention import (
    Label,
    Prediction,
    Report,
    SidecarMetaRow,
    evaluate,
    load_labels,
    load_sidecar,
    wilson_ci_95,
    write_template,
)
from evals.prepare_retention_sample import (
    assign_event_groups_to_splits,
    compute_inter_annotator_agreement,
)
from evals.replay_retention import (
    SnapshotArticle,
    SnapshotFile,
    compute_snapshot_sha256,
    replay_snapshot,
    run_calibration_grid,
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


def synthetic_with_sidecar(
    tmp_path: Path,
    *,
    overlap_cluster: bool = False,
    overlap_event_group: bool = False,
) -> tuple[list[Label], dict[UUID, SidecarMetaRow], Path]:
    path = tmp_path / "labels.csv"
    write_template(path)
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    vss_val_idx = 0
    ord_cal_lang_cnt = {"vi": 0, "en": 0}
    ord_val_lang_cnt = {"vi": 0, "en": 0}
    sidecar_items: list[dict[str, object]] = []
    published = datetime(2026, 1, 1, tzinfo=UTC)

    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(Label.model_fields), lineterminator="\n")
        writer.writeheader()
        for i, row in enumerate(rows):
            cat = row["category"]
            split = row["split"]
            lang = row["lang"]
            aid = UUID(int=i + 1)
            if cat == "major_multisource":
                tier = "high_value"
                is_ss, is_standalone = False, False
            elif cat == "deep_analysis":
                tier = "important"
                is_ss, is_standalone = False, False
            elif cat == "duplicate":
                tier = "standard"
                is_ss, is_standalone = False, False
            elif cat == "ordinary":
                tier = "standard"
                if split == "calibration":
                    ord_cal_lang_cnt[lang] += 1
                    is_ss = ord_cal_lang_cnt[lang] <= 9
                else:
                    ord_val_lang_cnt[lang] += 1
                    is_ss = ord_val_lang_cnt[lang] <= 6
                is_standalone = is_ss
            else:  # valuable_single_source
                is_ss = True
                if split == "validation":
                    vss_val_idx += 1
                    tier = "high_value" if vss_val_idx <= 4 else "important"
                    is_standalone = vss_val_idx <= 8
                else:
                    tier = "high_value" if i % 4 == 0 else "important"
                    is_standalone = True

            writer.writerow(
                {
                    **row,
                    "article_id": str(aid),
                    "cluster_id": "same" if overlap_cluster else str(i),
                    "url": f"https://example.invalid/{i}",
                    "expected_tier": tier,
                    "reviewer": "fixture",
                    "rationale": "test only",
                }
            )
            sidecar_items.append(
                {
                    "article_id": str(aid),
                    "event_group_id": "shared_evt" if overlap_event_group else f"evt_{i}",
                    "publisher": f"pub_{i % 6}",
                    "is_single_source": is_ss,
                    "is_standalone": is_standalone,
                    "published_at": published.isoformat(),
                    "text_bytes": 1800,
                    "chunk_count": 2,
                }
            )

    labels = load_labels(path)
    sidecar_path = tmp_path / "labels.meta.json"
    import json

    sidecar_path.write_text(json.dumps({"items": sidecar_items}), encoding="utf-8")
    sidecar_map, _ = load_sidecar(sidecar_path, labels)
    return labels, sidecar_map, path


def test_empty_template_cell_quota_and_contamination_block(tmp_path: Path) -> None:
    blank = tmp_path / "blank.csv"
    write_template(blank)
    with pytest.raises(ValueError):
        load_labels(blank)
    with pytest.raises(ValueError, match="overlaps"):
        synthetic_with_sidecar(tmp_path / "c1", overlap_cluster=True) if (
            (tmp_path / "c1").mkdir(exist_ok=True) or True
        ) else None
    (tmp_path / "c2").mkdir(exist_ok=True)
    with pytest.raises(ValueError, match="overlaps splits"):
        synthetic_with_sidecar(tmp_path / "c2", overlap_event_group=True)


def test_strict_join_sidecar_required_and_snapshot_check(tmp_path: Path) -> None:
    rows, sidecar, _ = synthetic_with_sidecar(tmp_path)
    report = Report(policy_version="fixture", items=[predict(r) for r in rows])

    # Validation without sidecar MUST fail closed (BLOCKED, Spec 10 Section 5.1/5.2)
    with pytest.raises(ValueError, match="Sidecar"):
        evaluate(rows, report, "validation")

    # Missing, wrong deadline, pending_review, duplicate, and snapshot mismatch all block
    with pytest.raises(ValueError, match="Missing"):
        evaluate(rows, Report(policy_version="fixture", items=[]), "validation", sidecar=sidecar)

    bad_deadline = Report(policy_version="fixture", items=[predict(r) for r in rows])
    bad_deadline.items[-1].retain_until = None
    with pytest.raises(ValueError, match="deadline"):
        evaluate(rows, bad_deadline, "validation", sidecar=sidecar)

    bad_pending = Report(policy_version="fixture", items=[predict(r) for r in rows])
    bad_pending.items[-1].retention_tier = "pending_review"
    with pytest.raises(ValueError, match="unresolved"):
        evaluate(rows, bad_pending, "validation", sidecar=sidecar)

    bad_dup = Report(policy_version="fixture", items=[predict(r) for r in rows])
    bad_dup.items.append(bad_dup.items[0])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(rows, bad_dup, "validation", sidecar=sidecar)

    bad_pub = {r.article_id: datetime(2026, 2, 1, tzinfo=UTC) for r in rows}
    with pytest.raises(ValueError, match="disagrees with snapshot"):
        evaluate(rows, report, "validation", sidecar=sidecar, snapshot_published=bad_pub)


def test_seven_m3_validation_gates_and_wilson_ci(tmp_path: Path) -> None:
    rows, sidecar, _ = synthetic_with_sidecar(tmp_path)
    report = Report(policy_version="v2-single-source-01", items=[predict(r) for r in rows])

    assert evaluate(rows, report, "calibration", sidecar=sidecar)["status"] == "CALIBRATION"
    res_pass = evaluate(rows, report, "validation", sidecar=sidecar)
    assert res_pass["status"] == "PASS"
    assert all(res_pass["gates"].values())
    assert len(res_pass["gates"]) == 7
    assert sum(sum(v.values()) for v in res_pass["confusion_matrix_3x3"].values()) == 80

    # Verify Wilson 95% CI matches Spec 10 Section 5.2 example: 11/12 -> ~[0.646, 0.985]
    ci_11_12 = wilson_ci_95(11, 12)
    assert ci_11_12 is not None
    assert 0.64 <= ci_11_12[0] <= 0.65
    assert 0.98 <= ci_11_12[1] <= 0.99

    # 1. Single-source 30d recall MUST be 100%: downgrading 1 of 4 single-source 30d fails!
    rep_ss30 = Report(policy_version="v2-single-source-01", items=[predict(r) for r in rows])
    pred_map = {p.article_id: p for p in rep_ss30.items}
    val_ss30 = next(
        r
        for r in rows
        if r.split == "validation"
        and r.category == "valuable_single_source"
        and r.expected_tier == "high_value"
    )
    pred_map[val_ss30.article_id].retention_tier = "important"
    pred_map[val_ss30.article_id].retain_until = pred_map[
        val_ss30.article_id
    ].published_at + timedelta(days=14)
    res_ss30 = evaluate(rows, rep_ss30, "validation", sidecar=sidecar)
    assert res_ss30["status"] == "FAIL"
    assert res_ss30["gates"]["single_source_high_value_recall"] is False

    # 2. Ordinary single-source false retention <= 10%: 2/12 (>10%) fails, 1/12 (8.3%) passes!
    rep_ord = Report(policy_version="v2-single-source-01", items=[predict(r) for r in rows])
    pred_ord = {p.article_id: p for p in rep_ord.items}
    val_ord_ss = [
        r
        for r in rows
        if r.split == "validation"
        and r.category == "ordinary"
        and sidecar[r.article_id].is_single_source
    ]
    assert len(val_ord_ss) == 12
    pred_ord[val_ord_ss[0].article_id].retention_tier = "important"
    pred_ord[val_ord_ss[0].article_id].retain_until = pred_ord[
        val_ord_ss[0].article_id
    ].published_at + timedelta(days=14)
    assert evaluate(rows, rep_ord, "validation", sidecar=sidecar)["status"] == "PASS"

    pred_ord[val_ord_ss[1].article_id].retention_tier = "important"
    pred_ord[val_ord_ss[1].article_id].retain_until = pred_ord[
        val_ord_ss[1].article_id
    ].published_at + timedelta(days=14)
    res_ord_fail = evaluate(rows, rep_ord, "validation", sidecar=sidecar)
    assert res_ord_fail["status"] == "FAIL"
    assert res_ord_fail["gates"]["ordinary_single_source_false_retention"] is False

    # 3. Valuable single-source recall >= 90%: dropping 2/12 (83.3%) fails!
    rep_vss = Report(policy_version="v2-single-source-01", items=[predict(r) for r in rows])
    pred_vss = {p.article_id: p for p in rep_vss.items}
    val_vss_imp = [
        r
        for r in rows
        if r.split == "validation"
        and r.category == "valuable_single_source"
        and r.expected_tier == "important"
    ]
    for target in val_vss_imp[:2]:
        pred_vss[target.article_id].retention_tier = "standard"
        pred_vss[target.article_id].retain_until = pred_vss[
            target.article_id
        ].published_at + timedelta(days=7)
    res_vss_fail = evaluate(rows, rep_vss, "validation", sidecar=sidecar)
    assert res_vss_fail["status"] == "FAIL"
    assert res_vss_fail["gates"]["valuable_single_source_recall"] is False


def test_weighted_kappa_and_insufficient_quota_guard() -> None:
    ids = [UUID(int=i + 1) for i in range(10)]
    ann_a = {
        ids[0]: "standard",
        ids[1]: "standard",
        ids[2]: "standard",
        ids[3]: "standard",
        ids[4]: "important",
        ids[5]: "important",
        ids[6]: "important",
        ids[7]: "high_value",
        ids[8]: "high_value",
        ids[9]: "high_value",
    }
    ann_b = {**ann_a, ids[4]: "standard"}  # 9/10 exact, 1 adjacent disagreement
    res = compute_inter_annotator_agreement(ann_a, ann_b)
    assert res["exact_agreement"] == 0.9
    assert res["linear_weighted_kappa"] >= 0.85
    assert res["meets_kappa_070"] is True

    # Insufficient real pool refuses to synthesize or duplicate rows
    tiny = assign_event_groups_to_splits(
        [
            {
                "article_id": str(ids[0]),
                "url": "https://example.invalid/0",
                "event_group_id": "g0",
                "category": "ordinary",
                "lang": "vi",
                "age_hours": 200.0,
            }
        ]
    )
    assert tiny["status"] == "INSUFFICIENT_QUOTA"
    assert tiny["selected"] == []


def test_offline_replay_determinism_causality_and_grid_search(tmp_path: Path) -> None:
    vec = np.zeros(1024, dtype="<f4")
    vec[0] = 1.0
    emb_b64 = base64.b64encode(vec.tobytes()).decode("ascii")
    pub = datetime(2026, 1, 1, tzinfo=UTC)
    rows, sidecar, _ = synthetic_with_sidecar(tmp_path)

    articles: list[SnapshotArticle] = []
    for i, r in enumerate(rows):
        # Single-source high-value text vs ordinary text to verify deterministic replay
        if r.category == "valuable_single_source":
            body = (
                "Báo cáo của Ngân hàng Thế giới công bố quý IV/2026 dựa trên khảo sát trên "
                "1.200 doanh nghiệp xác nhận Nghị định 13/2023/NĐ-CP tác động sâu rộng. "
                "Tiến sĩ Trần Văn Minh, Giám đốc nghiên cứu Viện Kinh tế, cho biết quy mô đầu tư "
                "tăng 24% lên 3,5 tỷ USD.\n\n"
                "Nguyên nhân cốt lõi là do chi phí vốn giảm kéo theo làn sóng dịch chuyển chuỗi "
                "cung ứng bán dẫn vào khu vực.\n\n"
                "So với giai đoạn 2022–2024, năng suất lao động ngành công nghệ cao hơn 18% "
                "trong khi rủi ro lớn nhất nằm ở thiếu hụt kỹ sư thiết kế. "
                "Quy định áp dụng đối với toàn bộ doanh nghiệp hạ tầng số từ ngày 01/07/2026."
            )
        else:
            body = f"Tin ngắn thị trường ngày {i} cập nhật diễn biến thường ngày."
        articles.append(
            SnapshotArticle(
                article_id=r.article_id,
                published_at=pub,
                ingested_at=pub + timedelta(hours=1),
                source_slug="vnexpress_sohoa" if r.lang == "vi" else "cnbc_finance_tech",
                lang=r.lang,
                title=f"Tiêu đề bài báo {i}",
                lead_excerpt="Đoạn mở đầu ngắn.",
                clean_content=body,
                cluster_id=UUID(int=10_000 + i),
                chunk_count=2,
                entities=["nvidia"],
                event_embedding_b64=emb_b64,
            )
        )

    snap = SnapshotFile(
        snapshot_id="unit-snap-1",
        created_at_utc=pub + timedelta(days=10),
        sha256=compute_snapshot_sha256(articles),
        articles=articles,
    )
    rep1, diag1 = replay_snapshot(snap, policy_version="v2-single-source-01")
    rep2, diag2 = replay_snapshot(snap, policy_version="v2-single-source-01")
    assert rep1 == rep2
    assert diag1 == diag2
    assert rep1.snapshot_sha256 == snap.sha256

    grid = run_calibration_grid(snap, rows, sidecar)
    assert grid["total_grid_configs"] == 9
    assert grid["v1_baseline"]["policy_version"] == "v1"
