from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import sqrt
from uuid import UUID

import pytest

from src.core.config import Settings
from src.nlp.enrichment import encode_embedding_bytes
from src.retention.scoring import Candidate, score_cluster

START = datetime(2026, 1, 1, tzinfo=UTC)
KEYS = frozenset("abcdef")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)


def article(index: int, lang: str = "vi") -> Candidate:
    vector = [0.0] * 1024
    vector[index] = 1.0
    return Candidate(
        id=UUID(int=index),
        published_at=START + timedelta(hours=index),
        lang=lang,
        source_slug=f"paper{index}",
        title="Tin kinh tế",
        lead_excerpt="Giá dầu",
        clean_content="a" * 2000,
        event_embedding=encode_embedding_bytes(vector),
        entities=KEYS,
        relevant_entities=KEYS,
        simhash=None,
    )


def test_r_t09_incomplete_evidence_stays_pending(settings: Settings) -> None:
    invalid = [
        replace(article(0), event_embedding=None),
        replace(article(1), title=" "),
        replace(article(2), source_slug=""),
        replace(article(3), event_embedding=b"bad"),
        replace(article(4), event_embedding=bytes(4096)),
        replace(article(5), event_embedding=encode_embedding_bytes([float("nan")] * 1024)),
    ]
    for decision in score_cluster(invalid, settings).values():
        assert decision.retention_tier == "pending_review"
        assert decision.retain_until is None and decision.importance_score is None
        assert not decision.is_cluster_representative


def test_r_t10_twenty_near_copies_and_material_updates(settings: Settings) -> None:
    items = [replace(article(i), event_embedding=article(0).event_embedding) for i in range(20)]
    result = score_cluster(items, settings)
    assert sum(d.is_cluster_representative for d in result.values()) == 1
    assert result[items[1].id].decision_reasons == ["near_duplicate"]
    items[1] = replace(items[1], entities=KEYS | {"new"})
    items[2] = replace(items[2], title="Giá tăng 10%")
    assert sum(d.is_cluster_representative for d in score_cluster(items, settings).values()) == 3
    updates = [replace(item, title=f"Giá tăng {i}%") for i, item in enumerate(items)]
    capped = score_cluster(updates, settings)
    assert sum(d.is_cluster_representative for d in capped.values()) == 5
    assert capped == score_cluster(updates[::-1], settings)
    locked = [replace(item, locked_tier="important") for item in updates[-5:]]
    locked[0] = replace(locked[0], event_embedding=None)
    assert not score_cluster([*locked, article(0)], settings)[
        article(0).id
    ].is_cluster_representative


def test_r_t11_bilingual_representative_inherits_lifetime(settings: Settings) -> None:
    vi = article(0)
    en = replace(
        article(3, "en"),
        clean_content="News",
        lead_excerpt=None,
        entities=frozenset(),
        event_embedding=vi.event_embedding,
    )
    result = score_cluster([vi, article(1), article(2), en], settings)
    assert result[vi.id].importance_score == 87
    assert result[en.id].importance_score == 51
    for item in (vi, en):
        assert result[item.id].retention_tier == "high_value"
        assert result[item.id].retain_until == item.published_at + timedelta(days=30)


@pytest.mark.parametrize(("cosine", "expected"), [(0.79, 20), (0.8, 15), (0.90, 8), (0.95, 0)])
def test_novelty_thresholds(settings: Settings, cosine: float, expected: int) -> None:
    vec = [cosine, sqrt(1 - cosine**2)] + [0.0] * 1022
    item = replace(article(1), event_embedding=encode_embedding_bytes(vec), published_at=START)
    result = score_cluster([item, article(0)], settings)
    assert result[item.id].score_breakdown["novelty"] == expected
    assert result[article(0).id].score_breakdown["novelty"] == 20


def test_component_bounds_and_syndication(settings: Settings) -> None:
    items = [article(i, "en" if i in {2, 3} else "vi") for i in (0, 1, 2, 3, 4, 12)]
    decision = score_cluster(items, settings)[items[0].id]
    assert decision.importance_score == 100
    assert decision.score_breakdown == {
        "source_diversity": 25,
        "bilingual_coverage": 20,
        "novelty": 20,
        "event_significance": 15,
        "entity_relevance": 10,
        "content_quality": 10,
    }
    news = [
        replace(article(0), source_slug="vnexpress_sohoa", simhash=0),
        replace(article(1), source_slug="vnexpress_thegioi"),
        replace(article(2), simhash=3),
    ]
    assert score_cluster(news, settings)[news[0].id].score_breakdown["source_diversity"] == 0
    single = score_cluster([article(0)], settings)[article(0).id]
    assert single.retain_until == START + timedelta(days=7)
    assert single.importance_score == 40


def test_cross_language_counts_independent_publishers(settings: Settings) -> None:
    items = [
        article(0),
        article(1),
        replace(article(2, "en"), source_slug="press_world"),
        replace(article(3, "en"), source_slug="press_tech"),
    ]
    assert score_cluster(items, settings)[items[0].id].score_breakdown["bilingual_coverage"] == 15
