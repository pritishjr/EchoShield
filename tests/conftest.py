from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.api import websocket as ws_mod
from app.cache import redis_cache
from app.core import lifespan as lifespan_mod
from app.main import create_app
from app.services import pipeline
from app.workers import pool as worker_pool
from app.workers import transcribe


def make_wav_bytes(
    *,
    amp: float = 0.2,
    sample_rate: int = 16000,
    duration_s: float = 0.2,
    freq_hz: float = 440.0,
    channels: int = 1,
) -> bytes:
    t = np.linspace(
        0.0, duration_s, int(sample_rate * duration_s), endpoint=False, dtype=np.float32
    )
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    if channels == 2:
        wave = np.stack([wave, wave], axis=1)
    buf = io.BytesIO()
    soundfile.write(buf, wave, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_pcm16_bytes(
    *,
    amp: float = 0.2,
    sample_rate: int = 16000,
    duration_s: float = 0.2,
    freq_hz: float = 440.0,
) -> bytes:
    t = np.linspace(
        0.0, duration_s, int(sample_rate * duration_s), endpoint=False, dtype=np.float32
    )
    return (amp * np.sin(2.0 * np.pi * freq_hz * t) * 32767).astype("<i2").tobytes()


class StubWhisperModel:
    def __init__(self, text: str = "My SSN is 123-45-6789") -> None:
        self.text = text
        self.call_count = 0

    def transcribe(self, audio, *, language=None, beam_size=1, vad_filter=False):
        self.call_count += 1
        return [SimpleNamespace(text=self.text)], SimpleNamespace(language=language or "en")


class InMemoryRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.fail = False

    async def get(self, key: str) -> str | None:
        if self.fail:
            raise RedisError("redis unavailable")
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        if self.fail:
            raise RedisError("redis unavailable")
        self.store[key] = value

    async def ping(self) -> bool:
        if self.fail:
            raise RedisError("redis unavailable")
        return True

    async def aclose(self) -> None:
        return None


@pytest.fixture()
def wav_factory():
    return make_wav_bytes


@pytest.fixture()
def pcm16_factory():
    return make_pcm16_bytes


@pytest.fixture()
def integration_env(monkeypatch):
    """Full in-process FastAPI + real pipeline + fake Redis + stubbed Whisper worker."""
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None
    ws_mod._active_connections = 0

    fake_redis = InMemoryRedis()
    stub_model = StubWhisperModel()
    transcribe.set_model(stub_model)

    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(lifespan_mod, "create_redis_client", lambda: fake_redis)
        monkeypatch.setattr(lifespan_mod, "create_pool", lambda: executor)
        monkeypatch.setattr(lifespan_mod, "shutdown_pool", lambda: None)
        monkeypatch.setattr(worker_pool, "get_pool", lambda: executor)
        monkeypatch.setattr(redis_cache, "_client", fake_redis)
        monkeypatch.setattr(redis_cache, "_disabled", False)
        monkeypatch.setattr(redis_cache, "_circuit_open_until", 0.0)
        monkeypatch.setattr(redis_cache, "_probe_in_flight", False)

        with TestClient(create_app()) as client:
            yield SimpleNamespace(
                client=client,
                redis=fake_redis,
                model=stub_model,
            )

    transcribe.set_model(None)
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None
    ws_mod._active_connections = 0
