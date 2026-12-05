"""Lightweight thread-safe bounded TTL cache for read-heavy API endpoints."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any


class BoundedTTLCache:
    """In-memory LRU + TTL cache designed for single-worker FastAPI/Modal deployments."""

    def __init__(self, *, max_entries: int = 256) -> None:
        self._max_entries = max(16, max_entries)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any, *, ttl_sec: float) -> None:
        if ttl_sec <= 0:
            return
        expires_at = time.monotonic() + ttl_sec
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_GLOBAL_READ_CACHE = BoundedTTLCache(max_entries=256)


def get_read_cache() -> BoundedTTLCache:
    """Return process-wide read cache singleton."""
    return _GLOBAL_READ_CACHE


def invalidate_read_caches() -> None:
    """Clear cached read endpoints immediately after ingestion mutates the corpus."""
    _GLOBAL_READ_CACHE.clear()
