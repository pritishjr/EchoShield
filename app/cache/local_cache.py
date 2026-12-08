from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any

logger = logging.getLogger("cache.local")


class LocalCache:
    """Single-process bounded LRU + optional TTL cache for single-threaded asyncio."""

    def __init__(self, max_size: int = 2048, ttl_seconds: float | None = None) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._store.get(key)
        if entry is None:
            return None

        inserted_at, value = entry
        if self._is_expired(inserted_at):
            del self._store[key]
            logger.debug("local cache expired: %s", key)
            return None

        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: dict[str, Any]) -> None:
        now = time.monotonic()
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (now, value)

        # O(1) eviction from the LRU head keeps writes constant-time on the event loop.
        while len(self._store) > self._max_size:
            evicted_key, _ = self._store.popitem(last=False)
            logger.debug("local cache evicted: %s", evicted_key)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def _is_expired(self, inserted_at: float) -> bool:
        if self._ttl_seconds is None:
            return False
        return (time.monotonic() - inserted_at) > self._ttl_seconds
