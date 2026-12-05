import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from src.schemas import ID_TO_LABEL

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_SEG_UNDERSCORE_RE = re.compile(r"(?<=\w)_(?=\w)")
_WIRE_PREFIX_RE = re.compile(
    r"^(?:[\*\-\•\s]+)?(?:(?:update|refile|correct|wrapup)\s*\d*\s*[-:]\s*|"
    r"(?:\$[a-z]{1,6}\s*)+[-:]?\s*)+",
    flags=re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"\W+", flags=re.UNICODE)


def normalize_news_text(raw: str, *, replace_word_underscores: bool = False) -> str:
    """Normalize Unicode to NFC, strip raw URLs, and optionally undo word-segmentation '_'."""
    text = unicodedata.normalize("NFC", str(raw or "")).strip()
    text = _URL_RE.sub("", text)
    if replace_word_underscores:
        text = _WORD_SEG_UNDERSCORE_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def canonical_similarity_text(text: str) -> str:
    """Strip wire prefixes, cashtags, and bullets for near-duplicate & TF-IDF comparison."""
    norm = unicodedata.normalize("NFC", str(text or "")).strip()
    norm = _WIRE_PREFIX_RE.sub("", norm)
    norm = norm.lstrip("*-• ").strip()
    return _WHITESPACE_RE.sub(" ", norm).lower()


def fingerprint_text(text: str) -> str:
    """Punctuation-agnostic alphanumeric fingerprint to catch spacing/punctuation variants."""
    return _NON_ALNUM_RE.sub("", canonical_similarity_text(text))


def _dedup_internal_near_duplicates(df: pd.DataFrame, sim_threshold: float = 0.80) -> pd.DataFrame:
    """Remove internal near-duplicates within a corpus per language."""
    kept_parts: list[pd.DataFrame] = []
    for lg in ("vi", "en"):
        sub = df[df["lang"] == lg].reset_index(drop=True)
        if len(sub) <= 1:
            kept_parts.append(sub)
            continue
        vec = TfidfVectorizer(ngram_range=(1, 3), min_df=1)
        mat = vec.fit_transform(sub["text"].map(canonical_similarity_text))
        sims = cosine_similarity(mat)
        keep_flags = np.ones(len(sub), dtype=bool)
        for i in range(len(sub)):
            if not keep_flags[i]:
                continue
            dup_j = np.where(sims[i, i + 1 :] >= sim_threshold)[0] + (i + 1)
            keep_flags[dup_j] = False
        kept_parts.append(sub[keep_flags].copy())
    return pd.concat(kept_parts, ignore_index=True)


def _purge_cross_split_near_duplicates(
    target_df: pd.DataFrame,
    protected_df: pd.DataFrame,
    sim_threshold: float = 0.68,
) -> pd.DataFrame:
    """Remove rows from target_df with TF-IDF (1-3 gram) cosine sim >= threshold."""
    kept_parts: list[pd.DataFrame] = []
    for lg in ("vi", "en"):
        tgt = target_df[target_df["lang"] == lg].reset_index(drop=True)
        prot = protected_df[protected_df["lang"] == lg].reset_index(drop=True)
        if tgt.empty or prot.empty:
            kept_parts.append(tgt)
            continue
        tgt_clean = tgt["text"].map(canonical_similarity_text)
        prot_clean = prot["text"].map(canonical_similarity_text)

        vec_joint = TfidfVectorizer(ngram_range=(1, 3), min_df=1)
        vec_joint.fit(pd.concat([tgt_clean, prot_clean], ignore_index=True))
        sims_joint = cosine_similarity(
            vec_joint.transform(tgt_clean), vec_joint.transform(prot_clean)
        ).max(axis=1)

        vec_prot = TfidfVectorizer(ngram_range=(1, 3), min_df=1)
        prot_m = vec_prot.fit_transform(prot_clean)
        sims_prot = cosine_similarity(vec_prot.transform(tgt_clean), prot_m).max(axis=1)

        max_sims = np.maximum(sims_joint, sims_prot)
        kept_parts.append(tgt[max_sims < sim_threshold].copy())
    return pd.concat(kept_parts, ignore_index=True)


def _load_vi_finance_news_splits(seed: int, holdout_vi_finance: int = 320) -> pd.DataFrame:
    """Load authentic Vietnamese financial/economic news (duong2110/finance-sentiment-vietnamese).

    100% document-level human annotations (0% AI filtering, 0% ABSA aspect conflict).
    """
    rows: list[dict[str, object]] = []
    row_counter = 0
    for filename in ("test.csv", "val.csv", "train.csv"):
        local_file = hf_hub_download(
            repo_id="duong2110/finance-sentiment-vietnamese",
            filename=filename,
            repo_type="dataset",
        )
        df = pd.read_csv(local_file)
        for _, r in df.iterrows():
            lbl = int(r["sentiment"])
            if lbl not in ID_TO_LABEL:
                continue
            txt = normalize_news_text(str(r["text"]), replace_word_underscores=True)
            if len(txt) < 15:
                continue
            rows.append(
                {
                    "text": txt,
                    "label_id": lbl,
                    "label_name": ID_TO_LABEL[lbl],
                    "lang": "vi",
                    "source_dataset": "vi_finance_news",
                    "article_group_id": f"duong2110:{row_counter}",
                }
            )
            row_counter += 1

    base_df = pd.DataFrame(rows)
    base_df["fp"] = base_df["text"].map(fingerprint_text)
    base_df = (
        base_df[base_df["fp"].str.len() >= 10]
        .drop_duplicates(subset=["fp"])
        .drop(columns=["fp"])
        .reset_index(drop=True)
    )
    base_df = _dedup_internal_near_duplicates(base_df, sim_threshold=0.75)

    train_val_df, test_df = train_test_split(
        base_df,
        test_size=holdout_vi_finance,
        stratify=base_df["label_id"],
        random_state=seed,
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=250,
        stratify=train_val_df["label_id"],
        random_state=seed,
    )
    return pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="validation"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )


def _load_vi_uit_vsfc_human_consensus(seed: int) -> pd.DataFrame:
    """Load official UIT-VSFC 3-annotator human-consensus Vietnamese sentiment splits (>91% IAA)."""
    str_to_id = {"negative": 0, "neutral": 1, "positive": 2}
    split_files = {
        "train": "UIT-VSFC_train.csv",
        "validation": "UIT-VSFC_valid.csv",
        "test": "UIT-VSFC_test.csv",
    }
    dfs: dict[str, pd.DataFrame] = {}
    for split_name, fname in split_files.items():
        local_csv = hf_hub_download(
            repo_id="ura-hcmut/UIT-VSFC",
            filename=fname,
            repo_type="dataset",
        )
        raw_df = pd.read_csv(local_csv)
        part_rows: list[dict[str, object]] = []
        for idx, r in raw_df.iterrows():
            lbl_key = str(r.get("label") or "").strip().lower()
            if lbl_key not in str_to_id:
                continue
            lbl = str_to_id[lbl_key]
            txt = normalize_news_text(str(r.get("text") or ""))
            if len(txt) < 35:
                continue
            part_rows.append(
                {
                    "text": txt,
                    "label_id": lbl,
                    "label_name": ID_TO_LABEL[lbl],
                    "lang": "vi",
                    "source_dataset": "vi_uit_vsfc_consensus",
                    "article_group_id": f"vsfc:{split_name}:{idx}",
                }
            )
        dfs[split_name] = pd.DataFrame(part_rows).drop_duplicates(subset=["text"])

    # Class-balanced subsample of official train (~2,800) so total unique VI ~= total unique EN
    tr_full = dfs["train"]
    neu_tr = tr_full[tr_full["label_id"] == 1]
    neg_tr = tr_full[tr_full["label_id"] == 0].sample(
        n=min(1200, int((tr_full["label_id"] == 0).sum())), random_state=seed
    )
    pos_tr = tr_full[tr_full["label_id"] == 2].sample(
        n=min(1200, int((tr_full["label_id"] == 2).sum())), random_state=seed
    )
    tr_bal = pd.concat([neu_tr, neg_tr, pos_tr], ignore_index=True).assign(split="train")

    val_full = dfs["validation"]
    if len(val_full) > 250:
        val_sub, _ = train_test_split(
            val_full, train_size=250, stratify=val_full["label_id"], random_state=seed
        )
    else:
        val_sub = val_full

    return pd.concat(
        [
            tr_bal,
            val_sub.assign(split="validation"),
            dfs["test"].assign(split="test"),
        ],
        ignore_index=True,
    )


def _load_en_financial_phrasebank_75agree(seed: int) -> pd.DataFrame:
    """Load official FinancialPhraseBank Sentences_75Agree.txt (>=75% human consensus)."""
    zip_path = hf_hub_download(
        repo_id="takala/financial_phrasebank",
        filename="data/FinancialPhraseBank-v1.0.zip",
        repo_type="dataset",
    )
    str_to_id = {"negative": 0, "neutral": 1, "positive": 2}
    rows: list[dict[str, object]] = []
    with zipfile.ZipFile(zip_path) as zf:
        raw_txt = zf.read("FinancialPhraseBank-v1.0/Sentences_75Agree.txt").decode("latin-1")
        for idx, line in enumerate(raw_txt.splitlines()):
            if "@" not in line:
                continue
            sent_part, lbl_part = line.rsplit("@", 1)
            lbl_key = lbl_part.strip().lower()
            if lbl_key not in str_to_id:
                continue
            lbl = str_to_id[lbl_key]
            txt = normalize_news_text(sent_part)
            if len(txt) < 12:
                continue
            rows.append(
                {
                    "text": txt,
                    "label_id": lbl,
                    "label_name": ID_TO_LABEL[lbl],
                    "lang": "en",
                    "source_dataset": "en_financial_phrasebank_75agree",
                    "article_group_id": f"fpb75:{idx}",
                }
            )

    base_df = pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)
    base_df = _dedup_internal_near_duplicates(base_df, sim_threshold=0.78)
    train_df, temp_df = train_test_split(
        base_df, test_size=0.28, stratify=base_df["label_id"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.58, stratify=temp_df["label_id"], random_state=seed
    )
    return pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="validation"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )


def _load_en_twitter_financial_news(seed: int) -> pd.DataFrame:
    """Load zeroshot/twitter-financial-news-sentiment (0=Bearish->0, 2=Neutral->1, 1=Bullish->2)."""
    label_remap = {0: 0, 2: 1, 1: 2}
    split_files = {"train": "sent_train.csv", "validation": "sent_valid.csv"}
    dfs: dict[str, pd.DataFrame] = {}

    for split_name, fname in split_files.items():
        local_csv = hf_hub_download(
            repo_id="zeroshot/twitter-financial-news-sentiment",
            filename=fname,
            repo_type="dataset",
        )
        raw_df = pd.read_csv(local_csv)
        part_rows: list[dict[str, object]] = []
        for idx, r in raw_df.iterrows():
            orig_lbl = int(r["label"])
            if orig_lbl not in label_remap:
                continue
            lbl = label_remap[orig_lbl]
            txt = normalize_news_text(str(r["text"]))
            if len(txt) < 18:
                continue
            part_rows.append(
                {
                    "text": txt,
                    "label_id": lbl,
                    "label_name": ID_TO_LABEL[lbl],
                    "lang": "en",
                    "source_dataset": "en_financial_news_headlines",
                    "article_group_id": f"twfin:{split_name}:{idx}",
                }
            )
        dfs[split_name] = pd.DataFrame(part_rows).drop_duplicates(subset=["text"])

    train_full = dfs["train"]
    if len(train_full) > 3600:
        train_df, _ = train_test_split(
            train_full, train_size=3600, stratify=train_full["label_id"], random_state=seed
        )
    else:
        train_df = train_full

    val_full = dfs["validation"]
    val_df, test_df = train_test_split(
        val_full, test_size=0.50, stratify=val_full["label_id"], random_state=seed
    )
    return pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="validation"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )


def build_bilingual_sentiment_datasets(
    output_dir: Path,
    seed: int = 42,
    holdout_per_lang: int = 500,
    force_rebuild: bool = False,
) -> dict[str, Path]:
    """Build 100%-human-labeled, zero-AI-filtered, leak-free bilingual Parquet splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": output_dir / "train.parquet",
        "validation": output_dir / "validation.parquet",
        "test_holdout": output_dir / "test_benchmark_1000.parquet",
    }
    if not force_rebuild and all(p.exists() and p.stat().st_size > 1024 for p in paths.values()):
        return paths

    vi_fin_holdout = int(holdout_per_lang * 0.64)
    parts = [
        _load_vi_finance_news_splits(seed, holdout_vi_finance=vi_fin_holdout),
        _load_vi_uit_vsfc_human_consensus(seed),
        _load_en_financial_phrasebank_75agree(seed),
        _load_en_twitter_financial_news(seed),
    ]
    combined = pd.concat(parts, ignore_index=True)
    combined["fp"] = combined["text"].map(fingerprint_text)
    combined = combined[combined["fp"].str.len() >= 10].copy()

    # 1. Untouched Human Holdout Test (500 VI + 500 EN, zero AI selection bias)
    raw_test = (
        combined[combined["split"] == "test"]
        .drop_duplicates(subset=["fp"])
        .drop_duplicates(subset=["article_group_id"])
        .reset_index(drop=True)
    )
    clean_test_pool = _dedup_internal_near_duplicates(raw_test, sim_threshold=0.80)

    vi_test_fin = clean_test_pool[
        (clean_test_pool["lang"] == "vi") & (clean_test_pool["source_dataset"] == "vi_finance_news")
    ]
    vi_test_vsfc = clean_test_pool[
        (clean_test_pool["lang"] == "vi")
        & (clean_test_pool["source_dataset"] == "vi_uit_vsfc_consensus")
    ]
    needed_vi = max(0, holdout_per_lang - len(vi_test_fin))
    if len(vi_test_vsfc) > needed_vi and needed_vi > 0:
        vi_vsfc_sample, _ = train_test_split(
            vi_test_vsfc,
            train_size=needed_vi,
            stratify=vi_test_vsfc["label_id"],
            random_state=seed,
        )
    else:
        vi_vsfc_sample = vi_test_vsfc.head(needed_vi)
    vi_holdout = pd.concat([vi_test_fin, vi_vsfc_sample], ignore_index=True)

    en_test_fpb = clean_test_pool[
        (clean_test_pool["lang"] == "en")
        & (clean_test_pool["source_dataset"] == "en_financial_phrasebank_75agree")
    ]
    en_test_tw = clean_test_pool[
        (clean_test_pool["lang"] == "en")
        & (clean_test_pool["source_dataset"] == "en_financial_news_headlines")
    ]
    fpb_take = min(len(en_test_fpb), int(holdout_per_lang * 0.80))
    if len(en_test_fpb) > fpb_take:
        en_fpb_sample, _ = train_test_split(
            en_test_fpb,
            train_size=fpb_take,
            stratify=en_test_fpb["label_id"],
            random_state=seed,
        )
    else:
        en_fpb_sample = en_test_fpb
    needed_en = max(0, holdout_per_lang - len(en_fpb_sample))
    if len(en_test_tw) > needed_en and needed_en > 0:
        en_tw_sample, _ = train_test_split(
            en_test_tw,
            train_size=needed_en,
            stratify=en_test_tw["label_id"],
            random_state=seed,
        )
    else:
        en_tw_sample = en_test_tw.head(needed_en)
    en_holdout = pd.concat([en_fpb_sample, en_tw_sample], ignore_index=True)

    holdout_df = (
        pd.concat([vi_holdout, en_holdout], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    test_fps = set(holdout_df["fp"])
    test_grps = set(holdout_df["article_group_id"])

    # 2. Untouched Human Validation split, purged of any overlap with Test
    val_raw = (
        combined[
            (combined["split"] == "validation")
            & (~combined["fp"].isin(test_fps))
            & (~combined["article_group_id"].isin(test_grps))
        ]
        .drop_duplicates(subset=["fp"])
        .reset_index(drop=True)
    )
    val_clean = _purge_cross_split_near_duplicates(val_raw, holdout_df, sim_threshold=0.68)
    val_fps = set(val_clean["fp"])
    val_grps = set(val_clean["article_group_id"])

    # 3. Clean Unique Train split, purged of any exact/group/near-dup overlap with Test+Val
    protected_eval = pd.concat([holdout_df, val_clean], ignore_index=True)
    train_raw = (
        combined[
            (combined["split"] == "train")
            & (~combined["fp"].isin(test_fps | val_fps))
            & (~combined["article_group_id"].isin(test_grps | val_grps))
        ]
        .drop_duplicates(subset=["fp"])
        .reset_index(drop=True)
    )
    train_clean = _purge_cross_split_near_duplicates(train_raw, protected_eval, sim_threshold=0.68)

    # Final exact train+val IDF verification pass so max(sim(test, train+val)) < 0.70 guaranteed
    tv_pool = pd.concat(
        [train_clean.assign(_sp="tr"), val_clean.assign(_sp="va")], ignore_index=True
    )
    tv_kept: list[pd.DataFrame] = []
    for lg in ("vi", "en"):
        tv_lg = tv_pool[tv_pool["lang"] == lg].reset_index(drop=True)
        te_lg = holdout_df[holdout_df["lang"] == lg].reset_index(drop=True)
        if tv_lg.empty or te_lg.empty:
            tv_kept.append(tv_lg)
            continue
        vec_tv = TfidfVectorizer(ngram_range=(1, 3), min_df=1)
        m_tv = vec_tv.fit_transform(tv_lg["text"].astype(str).map(canonical_similarity_text))
        m_te = vec_tv.transform(te_lg["text"].astype(str).map(canonical_similarity_text))
        max_tv_s = cosine_similarity(m_tv, m_te).max(axis=1)
        tv_kept.append(tv_lg[max_tv_s < 0.70].copy())
    tv_verified = pd.concat(tv_kept, ignore_index=True)

    train_final = (
        tv_verified[tv_verified["_sp"] == "tr"]
        .drop(columns=["fp", "_sp"])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    val_final = (
        tv_verified[tv_verified["_sp"] == "va"].drop(columns=["fp", "_sp"]).reset_index(drop=True)
    )
    holdout_final = holdout_df.drop(columns=["fp"]).reset_index(drop=True)

    train_final.to_parquet(paths["train"], index=False)
    val_final.to_parquet(paths["validation"], index=False)
    holdout_final.to_parquet(paths["test_holdout"], index=False)
    return paths
