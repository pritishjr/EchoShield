from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal
from urllib.parse import urlsplit

import redis.asyncio as redis
from redis.exceptions import RedisError

from app.core.config import settings

logger = logging.getLogger("cache.redis")

_client: redis.Redis | None = None
_disabled: bool = False
_circuit_open_until: float = 0.0
_probe_in_flight: bool = False


def create_redis_client() -> redis.Redis | None:
    """Create the process-wide async Redis client once at startup, or disable if URL is empty."""
    global _client, _disabled, _circuit_open_until, _probe_in_flight
    if _client is not None or _disabled:
        raise RuntimeError(
            "create_redis_client() called but Redis is already initialized — "
            "it must be created exactly once, at startup."
        )

    redis_url = settings.REDIS_URL.strip()
    if not redis_url:
        _disabled = True
        _circuit_open_until = 0.0
        _probe_in_flight = False
        logger.info("REDIS_URL is empty — Tier 2 Redis cache disabled")
        return None

    parsed = urlsplit(redis_url)
    logger.info(
        "creating redis client: %s://%s:%s%s",
        parsed.scheme,
        parsed.hostname,
        parsed.port or 6379,
        parsed.path,
    )
    _client = redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=2.0,
    )
    _circuit_open_until = 0.0
    _probe_in_flight = False
    return _client


def get_redis_client() -> redis.Redis | None:
    if _disabled:
        return None
    if _client is None:
        raise RuntimeError(
            "get_redis_client() called before create_redis_client() — "
            "has app startup finished running?"
        )
    return _client


async def close_redis_client() -> None:
    global _client, _disabled, _circuit_open_until, _probe_in_flight
    _disabled = False
    _circuit_open_until = 0.0
    _probe_in_flight = False
    if _client is None:
        return
    client, _client = _client, None
    await client.aclose()


def _is_circuit_open() -> bool:
    return time.monotonic() < _circuit_open_until


def _enter_redis_call() -> tuple[bool, bool]:
    """Return (allowed, is_probe). Only one half-open probe runs after cooldown expiry."""
    global _probe_in_flight
    if _circuit_open_until == 0.0:
        return True, False
    if _is_circuit_open() or _probe_in_flight:
        return False, False
    _probe_in_flight = True
    return True, True


def _trip_circuit() -> None:
    global _circuit_open_until
    was_open = _is_circuit_open()
    _circuit_open_until = time.monotonic() + settings.REDIS_CIRCUIT_COOLDOWN_SECONDS
    if not was_open:
        logger.warning(
            "redis circuit opened for %.1fs after error",
            settings.REDIS_CIRCUIT_COOLDOWN_SECONDS,
        )


def _reset_circuit() -> None:
    global _circuit_open_until
    _circuit_open_until = 0.0


async def ping_redis() -> Literal["up", "down", "disabled"]:
    """Readiness probe respecting the cooldown circuit breaker to avoid hammering dead Redis."""
    global _probe_in_flight
    client = get_redis_client()
    if client is None:
        return "disabled"
    allowed, is_probe = _enter_redis_call()
    if not allowed:
        return "down"
    try:
        if await client.ping():
            _reset_circuit()
            return "up"
    except RedisError:
        _trip_circuit()
    finally:
        if is_probe:
            _probe_in_flight = False
    return "down"


async def get(key: str) -> dict[str, Any] | None:
    global _probe_in_flight
    client = get_redis_client()
    if client is None:
        return None
    allowed, is_probe = _enter_redis_call()
    if not allowed:
        return None

    try:
        raw = await client.get(key)
        _reset_circuit()
    except RedisError:
        logger.warning(
            "redis GET failed for key=%s — treating as cache miss", key, exc_info=True
        )
        _trip_circuit()
        return None
    finally:
        if is_probe:
            _probe_in_flight = False

    if raw is None:
        return None

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        logger.warning("redis value for key=%s was not valid JSON — treating as miss", key)
        return None

    if not isinstance(parsed, dict):
        logger.warning("redis value for key=%s was not a JSON object — treating as miss", key)
        return None
    return parsed


async def set(key: str, value: dict[str, Any], ttl_seconds: int | None = None) -> None:
    global _probe_in_flight
    client = get_redis_client()
    if client is None:
        return
    allowed, is_probe = _enter_redis_call()
    if not allowed:
        return

    ttl = ttl_seconds if ttl_seconds is not None else settings.REDIS_TTL_SECONDS
    try:
        await client.set(key, json.dumps(value), ex=ttl)
        _reset_circuit()
    except RedisError:
        logger.warning("redis SET failed for key=%s — entry not cached", key, exc_info=True)
        _trip_circuit()
    finally:
        if is_probe:
            _probe_in_flight = False
