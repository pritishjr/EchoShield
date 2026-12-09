from __future__ import annotations

import asyncio
import json
import logging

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
        self.ping_calls = 0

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
        self.ping_calls += 1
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
        assert fake.ping_calls == 0  # ping respects open circuit too

        # After cooldown expires and Redis recovers, circuit closes again
        now = 85.0
        fake.fail = False
        assert await redis_cache.get("ok") == {"redacted_text": "hello"}
        assert await redis_cache.ping_redis() == "up"
        assert fake.ping_calls == 1
    finally:
        await redis_cache.close_redis_client()


@pytest.mark.asyncio
async def test_redis_circuit_allows_single_half_open_probe(monkeypatch) -> None:
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    class _SlowFailRedis(_FakeRedis):
        async def get(self, key: str) -> str | None:
            nonlocal calls
            calls += 1
            started.set()
            await gate.wait()
            raise RedisError("still down")

    now = 100.0
    monkeypatch.setattr("app.cache.redis_cache.time.monotonic", lambda: now)
    monkeypatch.setattr(redis_cache.settings, "REDIS_CIRCUIT_COOLDOWN_SECONDS", 30.0)
    monkeypatch.setattr(redis_cache, "_client", _SlowFailRedis())
    monkeypatch.setattr(redis_cache, "_disabled", False)
    # Cooldown already expired (100.0 >= 90.0): circuit is half-open
    monkeypatch.setattr(redis_cache, "_circuit_open_until", 90.0)
    monkeypatch.setattr(redis_cache, "_probe_in_flight", False)

    try:
        probe_task = asyncio.create_task(redis_cache.get("k"))
        await started.wait()

        # Concurrent caller skips Redis immediately while single probe is in flight
        assert await redis_cache.get("k") is None
        assert calls == 1

        gate.set()
        assert await probe_task is None
        assert redis_cache._probe_in_flight is False
        assert redis_cache._is_circuit_open() is True
    finally:
        await redis_cache.close_redis_client()


@pytest.mark.asyncio
async def test_redis_create_client_redacts_password_in_logs(monkeypatch, caplog) -> None:
    await redis_cache.close_redis_client()
    monkeypatch.setattr(
        redis_cache.settings, "REDIS_URL", "redis://user:supersecret@localhost:6379/0"
    )
    monkeypatch.setattr(redis_cache.redis, "from_url", lambda *_a, **_kw: _FakeRedis())
    try:
        with caplog.at_level(logging.INFO, logger="cache.redis"):
            redis_cache.create_redis_client()
        assert "supersecret" not in caplog.text
        assert "redis://localhost:6379/0" in caplog.text
    finally:
        await redis_cache.close_redis_client()
