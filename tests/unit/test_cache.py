from __future__ import annotations

import json

import pytest
from redis.exceptions import RedisError

from app.cache import redis_cache
from app.cache.local_cache import LocalCache


def test_local_cache_lru_ttl_and_validation(monkeypatch) -> None:
    with pytest.raises(ValueError):
        LocalCache(max_size=0)
    with pytest.raises(ValueError):
        LocalCache(max_size=2, ttl_seconds=0)

    now = 100.0
    monkeypatch.setattr("app.cache.local_cache.time.monotonic", lambda: now)
    cache = LocalCache(max_size=2, ttl_seconds=10.0)
    cache.set("a", {"v": 1})
    cache.set("b", {"v": 2})
    assert cache.get("a") == {"v": 1}  # promotes 'a' so 'b' is LRU
    cache.set("c", {"v": 3})
    assert cache.get("b") is None
    assert cache.get("a") == {"v": 1}
    assert len(cache) == 2

    now = 115.0
    assert cache.get("a") is None
    assert len(cache) == 1
    cache.clear()
    assert len(cache) == 0


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.fail = False
        self.get_calls = 0
        self.set_calls = 0

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        if self.fail:
            raise RedisError("connection lost")
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.set_calls += 1
        if self.fail:
            raise RedisError("connection lost")
        self.store[key] = value

    async def ping(self) -> bool:
        if self.fail:
            raise RedisError("connection lost")
        return True

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_redis_cache_disabled_mode(monkeypatch) -> None:
    await redis_cache.close_redis_client()
    monkeypatch.setattr(redis_cache.settings, "REDIS_URL", "")
    try:
        assert redis_cache.create_redis_client() is None
        assert await redis_cache.ping_redis() == "disabled"
        assert await redis_cache.get("k") is None
        await redis_cache.set("k", {"redacted_text": "hi"})
    finally:
        await redis_cache.close_redis_client()


@pytest.mark.asyncio
async def test_redis_cache_circuit_breaker_and_corrupt_json(monkeypatch) -> None:
    fake = _FakeRedis()
    now = 50.0
    monkeypatch.setattr("app.cache.redis_cache.time.monotonic", lambda: now)
    monkeypatch.setattr(redis_cache.settings, "REDIS_CIRCUIT_COOLDOWN_SECONDS", 30.0)
    monkeypatch.setattr(redis_cache, "_client", fake)
    monkeypatch.setattr(redis_cache, "_disabled", False)
    monkeypatch.setattr(redis_cache, "_circuit_open_until", 0.0)

    try:
        # Non-object JSON and invalid JSON degrade cleanly to cache miss
        fake.store["scalar"] = "123"
        fake.store["broken"] = "{bad"
        assert await redis_cache.get("scalar") is None
        assert await redis_cache.get("broken") is None

        # Round-trip valid entry
        await redis_cache.set("ok", {"redacted_text": "hello"})
        assert json.loads(fake.store["ok"]) == {"redacted_text": "hello"}
        assert await redis_cache.get("ok") == {"redacted_text": "hello"}

        # Failure trips circuit; subsequent calls short-circuit without hitting Redis
        fake.fail = True
        calls_before = fake.get_calls
        assert await redis_cache.get("ok") is None
        assert fake.get_calls == calls_before + 1
        assert await redis_cache.get("ok") is None
        assert fake.get_calls == calls_before + 1  # skipped while circuit open
        assert await redis_cache.ping_redis() == "down"

        # After cooldown expires and Redis recovers, circuit closes again
        now = 85.0
        fake.fail = False
        assert await redis_cache.get("ok") == {"redacted_text": "hello"}
        assert await redis_cache.ping_redis() == "up"
    finally:
        await redis_cache.close_redis_client()
