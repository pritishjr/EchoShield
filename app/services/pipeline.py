from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.cache import redis_cache
from app.cache.hashing import audio_hash
from app.cache.local_cache import LocalCache
from app.core.config import settings
from app.core.metrics import CHUNKS_TOTAL, REDACTIONS_TOTAL
from app.redaction.patterns import RULESET_VERSION
from app.workers import pool
from app.workers.transcribe import transcribe_and_redact
from app.workers.types import AudioConfig, AudioDecodeError, TranscriptionResult

logger = logging.getLogger("services.pipeline")


class PipelineError(Exception):
    """Client-safe chunk error boundary raised by process_chunk()."""

    def __init__(self, message: str, *, code: str = "processing_failed") -> None:
        super().__init__(message)
        self.code = code


_local_cache = LocalCache(
    max_size=settings.LOCAL_CACHE_MAX_SIZE,
    ttl_seconds=settings.LOCAL_CACHE_TTL_SECONDS,
)
_background_tasks: set[asyncio.Task[Any]] = set()
_pool_semaphore: asyncio.Semaphore | None = None


def _get_pool_semaphore() -> asyncio.Semaphore:
    global _pool_semaphore
    if _pool_semaphore is None:
        limit = settings.MAX_INFLIGHT_POOL_TASKS or max(2, pool._resolve_worker_count() * 2)
        _pool_semaphore = asyncio.Semaphore(limit)
    return _pool_semaphore


async def process_chunk(
    audio_bytes: bytes,
    audio_cfg: AudioConfig | None = None,
) -> TranscriptionResult:
    """Process one audio chunk: hash -> Tier 1 -> Tier 2 -> worker pool -> write-back."""
    try:
        hashed_audio = audio_hash(audio_bytes)
    except ValueError as exc:
        CHUNKS_TOTAL.labels(status="error", source="none").inc()
        raise PipelineError("empty audio chunk", code="invalid_audio") from exc

    cfg = audio_cfg or AudioConfig(
        encoding="wav",
        sample_rate=settings.SAMPLING_RATE,
        language=settings.WHISPER_LANGUAGE,
    )
    key = _cache_key(hashed_audio, cfg)

    tier1_hit = _local_cache.get(key)
    if tier1_hit is not None:
        cached = _from_cache_entry(tier1_hit)
        if cached is not None:
            logger.debug("cache hit (tier1/local): %s", key)
            status = "silent" if cached.is_silent else "ok"
            CHUNKS_TOTAL.labels(status=status, source="tier1").inc()
            return cached

    tier2_hit = await redis_cache.get(key)
    if tier2_hit is not None:
        cached = _from_cache_entry(tier2_hit)
        if cached is not None:
            logger.debug("cache hit (tier2/redis): %s", key)
            _local_cache.set(key, tier2_hit)
            status = "silent" if cached.is_silent else "ok"
            CHUNKS_TOTAL.labels(status=status, source="tier2").inc()
            return cached

    logger.debug("cache miss (both tiers) — submitting to worker pool: %s", key)
    result = await _run_in_pool(audio_bytes, cfg)

    entry = _to_cache_entry(result)
    _local_cache.set(key, entry)
    _fire_and_forget(redis_cache.set(key, entry))
    status = "silent" if result.is_silent else "ok"
    CHUNKS_TOTAL.labels(status=status, source="worker").inc()
    if result.redaction_count > 0:
        REDACTIONS_TOTAL.inc(result.redaction_count)
    return result


def _cache_key(hashed_audio: str, cfg: AudioConfig) -> str:
    language = cfg.language or "auto"
    rate = "hdr" if cfg.encoding == "wav" else str(cfg.sample_rate)
    return (
        f"{hashed_audio}:{cfg.encoding}:{rate}:{language}:"
        f"{settings.MODEL_NAME}:{settings.COMPUTE_TYPE}:{RULESET_VERSION}"
    )


async def _run_in_pool(audio_bytes: bytes, cfg: AudioConfig) -> TranscriptionResult:
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(settings.CHUNK_TIMEOUT_SECONDS):
            async with _get_pool_semaphore():
                return await loop.run_in_executor(
                    pool.get_pool(), transcribe_and_redact, audio_bytes, cfg
                )
    except TimeoutError as exc:
        CHUNKS_TOTAL.labels(status="error", source="none").inc()
        logger.warning("chunk transcription timed out after %.1fs", settings.CHUNK_TIMEOUT_SECONDS)
        raise PipelineError("chunk transcription timed out", code="timeout") from exc
    except AudioDecodeError as exc:
        CHUNKS_TOTAL.labels(status="error", source="none").inc()
        logger.warning("audio decode failed for chunk: %s", exc)
        raise PipelineError("could not decode audio chunk", code="invalid_audio") from exc
    except Exception as exc:
        CHUNKS_TOTAL.labels(status="error", source="none").inc()
        logger.exception("unexpected worker failure")
        raise PipelineError("transcription failed", code="internal_error") from exc


def _to_cache_entry(result: TranscriptionResult) -> dict[str, Any]:
    return {
        "redacted_text": result.redacted_text,
        "redaction_count": result.redaction_count,
        "language": result.language,
        "is_silent": result.is_silent,
    }


def _from_cache_entry(entry: dict[str, Any]) -> TranscriptionResult | None:
    redacted_text = entry.get("redacted_text")
    if not isinstance(redacted_text, str):
        logger.warning("ignoring malformed cache entry missing string redacted_text")
        return None
    language = entry.get("language")
    if language is not None and not isinstance(language, str):
        logger.warning("ignoring malformed cache entry with non-string language")
        return None
    try:
        redaction_count = int(entry.get("redaction_count", 0))
    except (TypeError, ValueError):
        logger.warning("ignoring malformed cache entry with non-integer redaction_count")
        return None
    return TranscriptionResult(
        redacted_text=redacted_text,
        redaction_count=redaction_count,
        language=language,
        duration_ms=0.0,
        is_silent=bool(entry.get("is_silent", False)),
    )


def _fire_and_forget(coro: Any) -> None:
    task = asyncio.create_task(_log_background_failure(coro))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def _log_background_failure(coro: Any) -> None:
    try:
        await coro
    except Exception:
        logger.exception("background cache write failed unexpectedly")


async def drain_background_tasks(timeout: float = 5.0) -> None:
    """Await in-flight fire-and-forget cache writes during shutdown before closing Redis."""
    if not _background_tasks:
        return
    pending_snapshot = list(_background_tasks)
    _done, pending = await asyncio.wait(pending_snapshot, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
