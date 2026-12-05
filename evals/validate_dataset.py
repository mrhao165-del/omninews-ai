"""Validate golden_bilingual_qa.jsonl schema, balance, NFC hygiene, and DB/Qdrant parity."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

MONOREPO_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = MONOREPO_ROOT / "apps" / "api"
for _p in (str(MONOREPO_ROOT), str(API_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evals.metrics import normalize_article_url  # noqa: E402
from evals.schemas import GoldenCategory, GoldenSample  # noqa: E402

DEFAULT_DATASET_PATH = MONOREPO_ROOT / "evals" / "datasets" / "golden_bilingual_qa.jsonl"
EXPECTED_CATEGORIES: dict[GoldenCategory, int] = {
    "vi_domestic": 20,
    "en_only_to_vi_answer": 20,
    "cross_lingual_synthesis": 20,
    "temporal_and_trend": 20,
    "adversarial_and_oos": 20,
}


def load_and_validate_schema(dataset_path: Path) -> list[GoldenSample]:
    """Load JSONL dataset and enforce strict count, balance, uniqueness, URL & NFC invariants."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")

    samples: list[GoldenSample] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    errors: list[str] = []

    raw_lines = dataset_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            sample = GoldenSample.model_validate(obj)
        except Exception as exc:
            errors.append(f"Line {line_no}: invalid GoldenSample JSON ({exc})")
            continue

        if sample.id in seen_ids:
            errors.append(f"Line {line_no}: duplicate sample id '{sample.id}'")
        seen_ids.add(sample.id)

        q_norm = unicodedata.normalize("NFC", sample.question_vi).strip().lower()
        if q_norm in seen_questions:
            errors.append(f"Line {line_no}: duplicate question '{sample.question_vi[:60]}'")
        seen_questions.add(q_norm)

        if unicodedata.normalize("NFC", sample.question_vi) != sample.question_vi:
            errors.append(f"Line {line_no} ({sample.id}): question_vi is not NFC normalized")
        if unicodedata.normalize("NFC", sample.ground_truth_vi) != sample.ground_truth_vi:
            errors.append(f"Line {line_no} ({sample.id}): ground_truth_vi is not NFC normalized")

        for u in sample.gold_article_urls:
            parsed = urlparse(u)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                errors.append(f"Line {line_no} ({sample.id}): invalid gold URL '{u}'")

        if sample.category == "vi_domestic":
            if not sample.gold_article_urls or "vi" not in sample.expected_source_langs:
                errors.append(f"{sample.id}: vi_domestic requires VI gold_article_urls")
        elif sample.category == "en_only_to_vi_answer":
            if not sample.gold_article_urls or sample.expected_source_langs != ["en"]:
                errors.append(
                    f"{sample.id}: en_only_to_vi_answer requires expected_source_langs=['en']"
                )
        elif sample.category == "cross_lingual_synthesis":
            has_both = set(sample.expected_source_langs) == {"vi", "en"}
            if len(sample.gold_article_urls) < 2 or not has_both:
                errors.append(
                    f"{sample.id}: cross_lingual_synthesis requires >=2 URLs and ['vi', 'en']"
                )
        elif sample.category == "temporal_and_trend":
            if not sample.expected_sql_stats:
                errors.append(f"{sample.id}: temporal_and_trend must set expected_sql_stats=True")
        elif sample.category == "adversarial_and_oos":
            if not sample.expected_refusal or sample.gold_article_urls:
                errors.append(
                    f"{sample.id}: adversarial_and_oos requires expected_refusal=True, no URLs"
                )

        samples.append(sample)

    counts = Counter(s.category for s in samples)
    if len(samples) != 100:
        errors.append(f"Expected exactly 100 samples, found {len(samples)}")
    for cat, expected in EXPECTED_CATEGORIES.items():
        if counts[cat] != expected:
            errors.append(f"Category '{cat}': expected {expected}, found {counts[cat]}")

    if errors:
        raise ValueError("Golden dataset schema validation failed:\n- " + "\n- ".join(errors))
    return samples


async def verify_corpus_grounding(samples: list[GoldenSample]) -> tuple[int, int]:
    """Verify every referenced gold_article_url exists in BOTH PostgreSQL and Qdrant."""
    from qdrant_client import AsyncQdrantClient
    from sqlalchemy import select

    from src.core.config import get_settings
    from src.db.models import Article
    from src.db.session import get_session_factory

    settings = get_settings()
    sf = get_session_factory()
    async with sf() as session:
        pg_rows = (await session.execute(select(Article.canonical_url, Article.lang))).all()
    pg_url_to_lang = {normalize_article_url(str(u)): str(lang) for u, lang in pg_rows}

    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=10,
        check_compatibility=False,
    )
    qdrant_urls: set[str] = set()
    try:
        offset = None
        while True:
            pts, next_offset = await qdrant.scroll(
                collection_name=settings.qdrant_collection,
                limit=256,
                offset=offset,
                with_payload=["url"],
                with_vectors=False,
            )
            for pt in pts:
                u = str((pt.payload or {}).get("url") or "")
                if u:
                    qdrant_urls.add(normalize_article_url(u))
            if next_offset is None:
                break
            offset = next_offset
    finally:
        await qdrant.close()

    missing_pg: list[str] = []
    missing_qdrant: list[str] = []
    lang_mismatches: list[str] = []
    checked_urls = 0

    for sample in samples:
        if not sample.gold_article_urls:
            continue
        found_langs: set[str] = set()
        for raw_url in sample.gold_article_urls:
            checked_urls += 1
            norm = normalize_article_url(raw_url)
            if norm not in pg_url_to_lang:
                missing_pg.append(f"{sample.id}: {raw_url}")
            else:
                found_langs.add(pg_url_to_lang[norm])
            if norm not in qdrant_urls:
                missing_qdrant.append(f"{sample.id}: {raw_url}")
        if sample.category == "en_only_to_vi_answer" and found_langs != {"en"}:
            lang_mismatches.append(f"{sample.id}: expected only 'en' URLs, got {found_langs}")
        if sample.category == "vi_domestic" and found_langs != {"vi"}:
            lang_mismatches.append(f"{sample.id}: expected only 'vi' URLs, got {found_langs}")
        if sample.category == "cross_lingual_synthesis" and found_langs != {"vi", "en"}:
            lang_mismatches.append(f"{sample.id}: expected both 'vi' & 'en', got {found_langs}")

    if missing_pg or missing_qdrant or lang_mismatches:
        details = [
            f"Missing in PG ({len(missing_pg)}): {missing_pg[:5]}",
            f"Missing in Qdrant ({len(missing_qdrant)}): {missing_qdrant[:5]}",
            f"Lang mismatches ({len(lang_mismatches)}): {lang_mismatches[:5]}",
        ]
        raise ValueError("Corpus grounding check failed:\n" + "\n".join(details))
    return checked_urls, len(qdrant_urls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate golden_bilingual_qa.jsonl integrity")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="Validate schema, balance, NFC, and URL syntax without querying live DB/Qdrant (CI)",
    )
    args = parser.parse_args()

    samples = load_and_validate_schema(args.dataset)
    print(
        f"[OK] Schema validated: {len(samples)} samples "
        "(20 x 5 categories), 0 duplicates, NFC clean"
    )
    if not args.schema_only:
        checked, q_total = asyncio.run(verify_corpus_grounding(samples))
        print(
            f"[OK] Corpus grounding verified: {checked}/{checked} gold URLs exist in PostgreSQL "
            f"AND Qdrant ({q_total} unique indexed article URLs)."
        )


if __name__ == "__main__":
    main()
