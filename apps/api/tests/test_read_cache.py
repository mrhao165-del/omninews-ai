import time

from src.core.read_cache import BoundedTTLCache, get_read_cache, invalidate_read_caches


def test_bounded_ttl_cache_expiry_and_lru_eviction() -> None:
    cache = BoundedTTLCache(max_entries=16)
    for idx in range(20):
        cache.set(f"k:{idx}", idx, ttl_sec=10.0)

    # First 4 items were evicted once size exceeded 16
    assert cache.get("k:0") is None
    assert cache.get("k:3") is None
    assert cache.get("k:4") == 4
    assert cache.get("k:19") == 19

    # Short TTL entry expires deterministically
    cache.set("ephemeral", "ok", ttl_sec=0.05)
    assert cache.get("ephemeral") == "ok"
    time.sleep(0.08)
    assert cache.get("ephemeral") is None


def test_invalidate_read_caches_clears_singleton() -> None:
    singleton = get_read_cache()
    singleton.set("sample:key", {"total": 42}, ttl_sec=30.0)
    assert singleton.get("sample:key") == {"total": 42}

    invalidate_read_caches()
    assert singleton.get("sample:key") is None
