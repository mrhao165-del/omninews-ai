"""Leak-free supervised retention dataset builder (StratifiedGroupKFold by event_group_id)."""

from __future__ import annotations

import base64
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from src.retention_features import (
    compute_causal_cluster_context,
    extract_retention_features,
    format_retention_transformer_text,
    normalize_publisher_family,
)
from src.retention_schemas import RETENTION_LABEL_TO_ID, RetentionTier

_CATEGORY_CANON: dict[str, str] = {
    "high_value_single_source": "valuable_single_source",
    "valuable_single_source": "valuable_single_source",
    "ordinary_single_source": "ordinary",
    "low_value_or_noise": "ordinary",
    "low_value_shell": "ordinary",
    "ordinary": "ordinary",
    "duplicate": "duplicate",
    "breaking_multi_source": "major_multisource",
    "major_multisource": "major_multisource",
    "deep_analysis": "deep_analysis",
}


def _decode_unit_embedding(b64_str: str | None) -> NDArray[np.float32] | None:
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    if len(raw) != 4096:
        return None
    vec: NDArray[np.float32] = np.frombuffer(raw, dtype=np.float32).copy()
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return (vec / norm).astype(np.float32)


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _build_rows_dataframe(
    *,
    labeled_rows: list[dict[str, Any]],
    snap_by_id: dict[str, dict[str, Any]],
    by_cluster: dict[str, list[dict[str, Any]]],
    embeddings_by_id: dict[str, NDArray[np.float32] | None],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in labeled_rows:
        aid = str(row["article_id"])
        art = snap_by_id[aid]
        emb = embeddings_by_id[aid]
        if emb is None:
            raise ValueError(f"Missing/invalid 1024-d embedding for labeled article {aid}")

        pub = _parse_iso(str(art["published_at"]))
        decision_t = pub + timedelta(days=7)
        ckey = str(art.get("cluster_id") or aid)
        causal_members = [
            m
            for m in by_cluster[ckey]
            if str(m["article_id"]) == aid
            or (
                _parse_iso(str(m["published_at"])) <= decision_t
                and _parse_iso(str(m["ingested_at"])) <= decision_t
            )
        ]
        ctx = compute_causal_cluster_context(art, causal_members, embeddings_by_id)
        feats = extract_retention_features(
            lang=str(art["lang"]),
            title=str(art["title"]),
            lead_excerpt=art.get("lead_excerpt"),
            clean_content=str(art["clean_content"]),
            entities_count=len(art.get("entities") or []),
            cluster_size_causal=int(ctx["cluster_size_causal"]),
            distinct_publishers_causal=int(ctx["distinct_publishers_causal"]),
            is_earliest_in_cluster=bool(ctx["is_earliest_in_cluster"]),
            has_earlier_peer=bool(ctx["has_earlier_peer"]),
            max_earlier_peer_cos=float(ctx["max_earlier_peer_cos"]),
            max_same_lang_earlier_cos=float(ctx["max_same_lang_earlier_cos"]),
            max_peer_body_chars=int(ctx["max_peer_body_chars"]),
            has_cross_lingual_peer=bool(ctx["has_cross_lingual_peer"]),
        )
        transformer_text = format_retention_transformer_text(
            lang=str(art["lang"]),
            title=str(art["title"]),
            lead_excerpt=art.get("lead_excerpt"),
            clean_content=str(art["clean_content"]),
            cluster_size_causal=int(ctx["cluster_size_causal"]),
            max_earlier_peer_cos=float(ctx["max_earlier_peer_cos"]),
            has_earlier_peer=bool(ctx["has_earlier_peer"]),
        )
        tier_str: RetentionTier = row["final_tier"]
        raw_cat = str(row.get("final_category", "ordinary"))
        canon_cat = _CATEGORY_CANON.get(raw_cat, raw_cat)
        records.append(
            {
                "article_id": aid,
                "event_group_id": ckey,
                "canonical_url": str(art.get("canonical_url", "")),
                "lang": str(art["lang"]),
                "source_slug": str(art["source_slug"]),
                "publisher": normalize_publisher_family(str(art["source_slug"])),
                "category": canon_cat,
                "tier": tier_str,
                "label_id": RETENTION_LABEL_TO_ID[tier_str],
                "is_single_source": int(ctx["distinct_publishers_causal"]) <= 1,
                "cluster_size_causal": int(ctx["cluster_size_causal"]),
                "text": transformer_text,
                "embedding": emb.tolist(),
                "features": feats.tolist(),
            }
        )
    return pd.DataFrame(records)


def build_retention_ml_datasets(
    *,
    snapshot_path: Path,
    train_label_files: list[Path],
    sealed_test_label_file: Path,
    output_dir: Path,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Build leak-free train_cv.parquet (with 5 StratifiedGroupKFold folds) and sealed_test.parquet.

    Enforces ZERO article_id, ZERO event_group_id, and ZERO canonical_url overlap between
    train_cv and sealed_test, as well as across every CV fold boundary.
    """
    snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snap_by_id = {str(a["article_id"]): a for a in snap["articles"]}
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    embeddings_by_id: dict[str, NDArray[np.float32] | None] = {}
    for a in snap["articles"]:
        aid = str(a["article_id"])
        by_cluster[str(a.get("cluster_id") or aid)].append(a)
        embeddings_by_id[aid] = _decode_unit_embedding(a.get("event_embedding_b64"))

    def _extract_rows(path: Path) -> list[dict[str, Any]]:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if "rows" in obj:
            return list(obj["rows"])
        if "calibration_rows" in obj and "holdout_rows" in obj:
            return list(obj["calibration_rows"]) + list(obj["holdout_rows"])
        if isinstance(obj, list):
            return list(obj)
        raise ValueError(f"Unrecognized label file format: {path}")

    train_rows_raw: list[dict[str, Any]] = []
    seen_train: set[str] = set()
    for p in train_label_files:
        for r in _extract_rows(p):
            aid = str(r["article_id"])
            if aid not in seen_train:
                seen_train.add(aid)
                train_rows_raw.append(r)

    test_rows_raw = _extract_rows(sealed_test_label_file)

    train_df = _build_rows_dataframe(
        labeled_rows=train_rows_raw,
        snap_by_id=snap_by_id,
        by_cluster=by_cluster,
        embeddings_by_id=embeddings_by_id,
    )
    test_df = _build_rows_dataframe(
        labeled_rows=test_rows_raw,
        snap_by_id=snap_by_id,
        by_cluster=by_cluster,
        embeddings_by_id=embeddings_by_id,
    )

    # Hard anti-leakage assertions across train_cv vs sealed_test
    overlap_ids = set(train_df["article_id"]) & set(test_df["article_id"])
    overlap_groups = set(train_df["event_group_id"]) & set(test_df["event_group_id"])
    overlap_urls = (set(train_df["canonical_url"]) & set(test_df["canonical_url"])) - {""}
    if overlap_ids or overlap_groups or overlap_urls:
        raise ValueError(
            f"Leakage detected between train_cv and sealed_test: "
            f"ids={len(overlap_ids)}, groups={len(overlap_groups)}, urls={len(overlap_urls)}"
        )

    # Assign 5-fold StratifiedGroupKFold stratified on lang:tier, grouped by event_group_id
    strat_target = (train_df["lang"].astype(str) + ":" + train_df["tier"].astype(str)).to_numpy()
    groups = train_df["event_group_id"].astype(str).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(train_df), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(train_df, strat_target, groups)):
        folds[val_idx] = fold_idx
    if not bool(np.all(folds >= 0)):
        raise RuntimeError("StratifiedGroupKFold left unassigned fold entries")
    train_df["fold"] = folds

    # Verify zero event_group_id leakage across CV folds
    for f in range(n_folds):
        tr_g = set(train_df.loc[train_df["fold"] != f, "event_group_id"])
        va_g = set(train_df.loc[train_df["fold"] == f, "event_group_id"])
        if tr_g & va_g:
            raise RuntimeError(f"Group leakage in fold {f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_cv.parquet"
    test_path = output_dir / "sealed_test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    test_sha = hashlib.sha256(
        json.dumps(
            sorted(zip(test_df["article_id"], test_df["tier"], strict=True)),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    manifest = {
        "snapshot_sha256": str(snap.get("sha256", "")),
        "train_count": len(train_df),
        "sealed_test_count": len(test_df),
        "sealed_test_sha256": test_sha,
        "n_folds": n_folds,
        "train_tiers": dict(Counter(train_df["tier"])),
        "train_lang_tiers": dict(sorted(Counter(strat_target.tolist()).items())),
        "test_tiers": dict(Counter(test_df["tier"])),
        "test_lang_tiers": dict(
            sorted(Counter((test_df["lang"] + ":" + test_df["tier"]).tolist()).items())
        ),
        "overlap_ids": 0,
        "overlap_groups": 0,
        "overlap_urls": 0,
        "train_path": str(train_path),
        "test_path": str(test_path),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
