"""Offline microbenchmark for the production scorer. Synthetic fixtures only."""

import json
import platform
import sys
import tracemalloc
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from uuid import UUID

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "api"))

from src.core.config import Settings  # noqa: E402
from src.retention.scoring import Candidate, score_cluster  # noqa: E402


def fixtures(size: int) -> list[list[Candidate]]:
    rng = np.random.default_rng(145)
    clusters: list[list[Candidate]] = []
    epoch = datetime(2026, 1, 1, tzinfo=UTC)
    index = 0
    while index < size:
        cluster: list[Candidate] = []
        base = rng.standard_normal(1024)
        width = (1, 3, 6, 10)[len(clusters) % 4]
        for offset in range(min(width, size - index)):
            vec = base + rng.standard_normal(1024) * (offset / 10)
            lang = "vi" if index % 2 else "en"
            text = "Phân tích số liệu " if lang == "vi" else "Market analysis "
            cluster.append(
                Candidate(
                    id=UUID(int=index + 1),
                    published_at=epoch + timedelta(minutes=index),
                    source_slug=f"paper{offset % 5}_news",
                    lang=lang,
                    title=f"{text}{len(clusters)}",
                    lead_excerpt=text * 8,
                    clean_content=f"{index} " + text * (30 + (index % 7) * 80),
                    event_embedding=(vec / np.linalg.norm(vec)).astype("<f4").tobytes(),
                    entities=frozenset({"Company", "City", f"Event{len(clusters)}"}),
                    relevant_entities=frozenset({"Company", "City"}),
                    simhash=int.from_bytes(rng.bytes(8)),
                )
            )
            index += 1
        clusters.append(cluster)
    return clusters


def benchmark(size: int) -> dict[str, object]:
    # Use model defaults without reading .env files or production credentials.
    settings = Settings.model_construct()
    tracemalloc.start()
    clusters = fixtures(size)
    fixture_bytes = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()

    def run() -> Counter[str]:
        counts: Counter[str] = Counter()
        for cluster in clusters:
            decisions = score_cluster(cluster, settings)
            if decisions.keys() != {item.id for item in cluster}:
                raise ValueError("Incomplete decision set")
            counts.update(item.retention_tier for item in decisions.values())
        return counts

    counts = run()
    wall, cpu = [], []
    for _ in range(5):
        start, cpu_start = perf_counter(), process_time()
        result = run()
        wall.append(perf_counter() - start)
        cpu.append(process_time() - cpu_start)
        if counts != result:
            raise ValueError("Inconsistent tier counts")
    tracemalloc.start()
    run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {
        "articles": size,
        "clusters": len(clusters),
        "tier_counts": counts,
        "median_wall_ms": round(median(wall) * 1000, 2),
        "median_cpu_ms": round(median(cpu) * 1000, 2),
        "fixture_mib": round(fixture_bytes / 2**20, 3),
        "peak_scoring_kib": round(peak / 1024, 2),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.system(),
                "synthetic": [benchmark(size) for size in (1000, 10000)],
            },
            indent=2,
        )
    )
