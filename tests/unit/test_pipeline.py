from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.cache import redis_cache
from app.services import pipeline
from app.workers import pool as worker_pool
from app.workers.types import AudioConfig, AudioDecodeError, TranscriptionResult


@pytest.fixture(autouse=True)
def _reset_pipeline_state():
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None
    yield
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None


@pytest.mark.asyncio
async def test_pipeline_tiers_promotion_and_key_isolation(monkeypatch) -> None:
    redis_store: dict[str, dict] = {}
    worker_calls = 0

    async def fake_redis_get(key: str):
        return redis_store.get(key)

    async def fake_redis_set(key: str, value: dict, ttl_seconds=None):
        redis_store[key] = value

    def fake_worker(audio_bytes: bytes, cfg: AudioConfig) -> TranscriptionResult:
        nonlocal worker_calls
        worker_calls += 1
        return TranscriptionResult(
            redacted_text=f"ok:{cfg.encoding}:{cfg.language}",
            duration_ms=12.5,
            language=cfg.language or "en",
            redaction_count=1,
        )

    monkeypatch.setattr(redis_cache, "get", fake_redis_get)
    monkeypatch.setattr(redis_cache, "set", fake_redis_set)
    monkeypatch.setattr(pipeline, "transcribe_and_redact", fake_worker)

    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(worker_pool, "get_pool", lambda: executor)

        # 1. Dual miss -> runs worker, populates Tier 1 and Tier 2 (no raw_text)
        cfg_wav = AudioConfig(encoding="wav", sample_rate=16000, language="en")
        r1 = await pipeline.process_chunk(b"audio-1", cfg_wav)
        await pipeline.drain_background_tasks()
        assert worker_calls == 1
        assert r1.redacted_text == "ok:wav:en"
        assert r1.duration_ms == 12.5
        cached_val = next(iter(redis_store.values()))
        assert "raw_text" not in cached_val

        # 2. Tier 1 hit -> skips worker, duration_ms=0.0
        r2 = await pipeline.process_chunk(b"audio-1", cfg_wav)
        assert worker_calls == 1
        assert r2.duration_ms == 0.0

        # 3. Clear Tier 1 -> Tier 2 hit promotes back into Tier 1
        pipeline._local_cache.clear()
        r3 = await pipeline.process_chunk(b"audio-1", cfg_wav)
        assert worker_calls == 1
        assert r3.duration_ms == 0.0
        assert len(pipeline._local_cache) == 1

        # 4. Different encoding/language produces a distinct cache key
        cfg_pcm = AudioConfig(encoding="pcm16", sample_rate=16000, language="fr")
        r4 = await pipeline.process_chunk(b"audio-1", cfg_pcm)
        await pipeline.drain_background_tasks()
        assert worker_calls == 2
        assert r4.redacted_text == "ok:pcm16:fr"


@pytest.mark.asyncio
async def test_pipeline_never_caches_errors_and_enforces_timeout(monkeypatch) -> None:
    redis_writes = 0

    async def fake_redis_get(_key: str):
        return None

    async def fake_redis_set(_key: str, _value: dict, ttl_seconds=None):
        nonlocal redis_writes
        redis_writes += 1

    monkeypatch.setattr(redis_cache, "get", fake_redis_get)
    monkeypatch.setattr(redis_cache, "set", fake_redis_set)

    # Empty chunk -> invalid_audio
    with pytest.raises(pipeline.PipelineError) as exc_empty:
        await pipeline.process_chunk(b"")
    assert exc_empty.value.code == "invalid_audio"

    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(worker_pool, "get_pool", lambda: executor)

        # Decode error -> sanitized message, never cached
        def bad_decode(_b: bytes, _cfg: AudioConfig):
            raise AudioDecodeError("internal secret path")

        monkeypatch.setattr(pipeline, "transcribe_and_redact", bad_decode)
        with pytest.raises(pipeline.PipelineError) as exc_bad:
            await pipeline.process_chunk(b"corrupt")
        assert exc_bad.value.code == "invalid_audio"
        assert "secret" not in str(exc_bad.value)
        assert len(pipeline._local_cache) == 0
        assert redis_writes == 0

        # Timeout -> code="timeout", never cached
        import time

        def slow_worker(_b: bytes, _cfg: AudioConfig):
            time.sleep(0.2)
            return TranscriptionResult(redacted_text="late", duration_ms=200.0)

        monkeypatch.setattr(pipeline, "transcribe_and_redact", slow_worker)
        monkeypatch.setattr(pipeline.settings, "CHUNK_TIMEOUT_SECONDS", 0.05)
        with pytest.raises(pipeline.PipelineError) as exc_to:
            await pipeline.process_chunk(b"slow-audio")
        assert exc_to.value.code == "timeout"
        assert len(pipeline._local_cache) == 0
        assert redis_writes == 0


@pytest.mark.asyncio
async def test_drain_background_tasks_cancels_stuck_writes() -> None:
    started = asyncio.Event()

    async def stuck() -> None:
        started.set()
        await asyncio.sleep(10)

    pipeline._fire_and_forget(stuck())
    await started.wait()
    assert len(pipeline._background_tasks) == 1
    await pipeline.drain_background_tasks(timeout=0.05)
    assert len(pipeline._background_tasks) == 0


@pytest.mark.asyncio
async def test_pipeline_rejects_corrupt_language_and_shares_wav_key(monkeypatch) -> None:
    # Corrupt non-string language must degrade to miss instead of crashing TranscriptResponse
    assert pipeline._from_cache_entry({"redacted_text": "hi", "language": 12345}) is None

    # WAV cache key ignores caller sample_rate because WAV header carries its own rate
    k1 = pipeline._cache_key("abc", AudioConfig(encoding="wav", sample_rate=16000, language="en"))
    k2 = pipeline._cache_key("abc", AudioConfig(encoding="wav", sample_rate=48000, language="en"))
    k3 = pipeline._cache_key("abc", AudioConfig(encoding="pcm16", sample_rate=16000, language="en"))
    k4 = pipeline._cache_key("abc", AudioConfig(encoding="pcm16", sample_rate=48000, language="en"))
    assert k1 == k2
    assert k3 != k4


@pytest.mark.asyncio
async def test_pipeline_semaphore_backpressure_times_out_waiting_caller(monkeypatch) -> None:
    import threading

    release = threading.Event()
    entered = threading.Event()

    async def fake_redis_get(_key: str):
        return None

    async def fake_redis_set(_key: str, _value: dict, ttl_seconds=None):
        return None

    def blocking_worker(_b: bytes, _cfg: AudioConfig) -> TranscriptionResult:
        entered.set()
        release.wait(timeout=2.0)
        return TranscriptionResult(redacted_text="done", duration_ms=10.0)

    monkeypatch.setattr(redis_cache, "get", fake_redis_get)
    monkeypatch.setattr(redis_cache, "set", fake_redis_set)
    monkeypatch.setattr(pipeline, "transcribe_and_redact", blocking_worker)
    monkeypatch.setattr(pipeline.settings, "MAX_INFLIGHT_POOL_TASKS", 1)
    monkeypatch.setattr(pipeline.settings, "CHUNK_TIMEOUT_SECONDS", 0.08)

    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(worker_pool, "get_pool", lambda: executor)
        first = asyncio.create_task(pipeline.process_chunk(b"chunk-1"))
        await asyncio.to_thread(entered.wait, 1.0)

        # Second caller cannot acquire the 1-slot semaphore before CHUNK_TIMEOUT_SECONDS
        with pytest.raises(pipeline.PipelineError) as exc_info:
            await pipeline.process_chunk(b"chunk-2")
        assert exc_info.value.code == "timeout"

        release.set()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_lifespan_rollback_and_shutdown_order(monkeypatch) -> None:
    from fastapi import FastAPI

    from app.core import lifespan as lifespan_mod

    events: list[str] = []

    def fake_create_redis():
        events.append("create_redis")

    async def fake_close_redis():
        events.append("close_redis")

    async def fake_drain():
        events.append("drain")

    monkeypatch.setattr(lifespan_mod, "create_redis_client", fake_create_redis)
    monkeypatch.setattr(lifespan_mod, "close_redis_client", fake_close_redis)
    monkeypatch.setattr(lifespan_mod, "drain_background_tasks", fake_drain)
    monkeypatch.setattr(lifespan_mod, "shutdown_pool", lambda: events.append("shutdown_pool"))

    # Startup failure in create_pool must roll back Redis
    monkeypatch.setattr(
        lifespan_mod, "create_pool", lambda: (_ for _ in ()).throw(RuntimeError("pool boom"))
    )
    with pytest.raises(RuntimeError, match="pool boom"):
        async with lifespan_mod.lifespan(FastAPI()):
            pass
    assert events == ["create_redis", "close_redis"]

    # Clean lifecycle runs shutdown in exact order: pool -> drain -> close_redis
    events.clear()
    monkeypatch.setattr(lifespan_mod, "create_pool", lambda: events.append("create_pool"))
    async with lifespan_mod.lifespan(FastAPI()):
        events.append("running")
    assert events == [
        "create_redis",
        "create_pool",
        "running",
        "shutdown_pool",
        "drain",
        "close_redis",
    ]
