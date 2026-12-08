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
