from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from starlette.websockets import WebSocketDisconnect

from app.api import websocket as ws_mod
from app.cache import redis_cache
from app.core import lifespan as lifespan_mod
from app.core.metrics import CHUNKS_TOTAL, REDACTIONS_TOTAL, WS_REJECTIONS_TOTAL
from app.main import create_app
from app.schemas.audio import AudioStreamMessage
from app.services import pipeline
from app.workers import pool as worker_pool
from app.workers import transcribe

_message_adapter = TypeAdapter(AudioStreamMessage)


def _make_wav(amp: float = 0.2, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0.0, 0.2, int(sample_rate * 0.2), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    soundfile.write(buf, wave, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_pcm16(amp: float = 0.2, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0.0, 0.2, int(sample_rate * 0.2), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t) * 32767).astype("<i2").tobytes()


class _StubModel:
    def transcribe(self, audio, *, language=None, beam_size=1, vad_filter=False):
        return (
            [SimpleNamespace(text="Contact alice@example.com")],
            SimpleNamespace(language=language or "en"),
        )


@pytest.fixture()
def api_client(monkeypatch):
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None
    ws_mod._active_connections = 0
    transcribe.set_model(_StubModel())

    redis_state = {"ping": "up"}

    async def fake_redis_get(_key: str):
        return None

    async def fake_redis_set(_key: str, _value: dict, ttl_seconds=None):
        return None

    async def fake_ping():
        return redis_state["ping"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(lifespan_mod, "create_redis_client", lambda: None)
        monkeypatch.setattr(lifespan_mod, "create_pool", lambda: executor)
        monkeypatch.setattr(lifespan_mod, "shutdown_pool", lambda: None)

        async def _noop_close() -> None:
            return None

        monkeypatch.setattr(lifespan_mod, "close_redis_client", _noop_close)
        monkeypatch.setattr(worker_pool, "get_pool", lambda: executor)
        monkeypatch.setattr(redis_cache, "get", fake_redis_get)
        monkeypatch.setattr(redis_cache, "set", fake_redis_set)
        monkeypatch.setattr("app.api.health.ping_redis", fake_ping)

        with TestClient(create_app()) as client:
            yield client, redis_state, executor

    transcribe.set_model(None)
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None
    ws_mod._active_connections = 0


def test_healthz_readyz_and_metrics(api_client, monkeypatch) -> None:
    client, redis_state, executor = api_client

    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "pool": "up", "redis": "up"}

    redis_state["ping"] = "down"
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "degraded", "pool": "up", "redis": "down"}

    # Broken pool must return 503 unready
    monkeypatch.setattr(executor, "_broken", "worker died", raising=False)
    r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "unready"

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "echoshield_active_connections" in m.text


def test_websocket_auth_and_query_validation(api_client, monkeypatch) -> None:
    client, _redis_state, _executor = api_client
    monkeypatch.setattr(ws_mod.settings, "API_KEY", "top-secret-key")
    unauth_before = WS_REJECTIONS_TOTAL.labels(reason="unauthorized")._value.get()
    chunks_before = CHUNKS_TOTAL.labels(status="ok", source="worker")._value.get()
    redactions_before = REDACTIONS_TOTAL._value.get()

    # Missing, wrong, and non-ASCII keys rejected cleanly (no TypeError)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/audio"):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/audio", headers={"X-API-Key": "wrong"}):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/audio", headers={"X-API-Key": b"h\xe9llo"}):
            pass
    assert WS_REJECTIONS_TOTAL.labels(reason="unauthorized")._value.get() == unauth_before + 3

    # Invalid query params rejected before accept
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/audio?encoding=mp3", headers={"Authorization": "Bearer top-secret-key"}
        ):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/audio?sample_rate=100", headers={"X-API-Key": "top-secret-key"}
        ):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/audio?language=english!!", headers={"X-API-Key": "top-secret-key"}
        ):
            pass

    # Valid X-API-Key header connects cleanly
    with client.websocket_connect("/ws/audio", headers={"X-API-Key": "top-secret-key"}):
        pass

    # Blank X-API-Key falls back to Authorization: Bearer and records chunk + redaction metrics
    with client.websocket_connect(
        "/ws/audio?encoding=wav&language=en",
        headers={"X-API-Key": "   ", "Authorization": "Bearer top-secret-key"},
    ) as ws:
        ws.send_bytes(_make_wav())
        msg = _message_adapter.validate_python(ws.receive_json())
        assert msg.type == "transcript"
        assert msg.seq == 1
        assert msg.redacted_text == "Contact [REDACTED_EMAIL]"
        assert msg.redaction_count == 1
        assert msg.language == "en"

    assert CHUNKS_TOTAL.labels(status="ok", source="worker")._value.get() == chunks_before + 1
    assert REDACTIONS_TOTAL._value.get() == redactions_before + 1


def test_websocket_pcm16_silence_errors_size_and_rate_limit(api_client, monkeypatch) -> None:
    client, _redis_state, _executor = api_client
    monkeypatch.setattr(ws_mod.settings, "API_KEY", None)
    monkeypatch.setattr(ws_mod.settings, "MAX_CHUNK_BYTES", 50_000)
    monkeypatch.setattr(ws_mod.settings, "RATE_LIMIT_CHUNKS_PER_MINUTE", 5)

    with client.websocket_connect("/ws/audio?encoding=pcm16&sample_rate=16000") as ws:
        # 1. Valid PCM16 speech
        ws.send_bytes(_make_pcm16(amp=0.2))
        m1 = _message_adapter.validate_python(ws.receive_json())
        assert m1.type == "transcript" and m1.seq == 1 and m1.is_silent is False

        # 2. Silent PCM16
        ws.send_bytes(_make_pcm16(amp=0.0))
        m2 = _message_adapter.validate_python(ws.receive_json())
        assert m2.type == "transcript" and m2.seq == 2 and m2.is_silent is True

        # 3. Non-binary text frame -> ErrorResponse, connection stays open
        ws.send_text("hello")
        m3 = _message_adapter.validate_python(ws.receive_json())
        assert m3.type == "error" and m3.seq == 3 and m3.code == "invalid_frame"

        # 4. Oversized payload -> payload_too_large
        ws.send_bytes(b"\x00" * 60_000)
        m4 = _message_adapter.validate_python(ws.receive_json())
        assert m4.type == "error" and m4.seq == 4 and m4.code == "payload_too_large"

        # 5. Odd-length PCM16 -> invalid_audio
        ws.send_bytes(b"\x01\x02\x03")
        m5 = _message_adapter.validate_python(ws.receive_json())
        assert m5.type == "error" and m5.seq == 5 and m5.code == "invalid_audio"

        # 6. 6th frame within 60s hits rate limit (5/min)
        ws.send_bytes(_make_pcm16(amp=0.2))
        m6 = _message_adapter.validate_python(ws.receive_json())
        assert m6.type == "error" and m6.seq == 6 and m6.code == "rate_limited"

    assert ws_mod._active_connections == 0


def test_websocket_max_connections_rejected(api_client, monkeypatch) -> None:
    client, _redis_state, _executor = api_client
    monkeypatch.setattr(ws_mod.settings, "API_KEY", None)
    monkeypatch.setattr(ws_mod.settings, "MAX_CONNECTIONS", 1)

    with client.websocket_connect("/ws/audio"):
        assert ws_mod._active_connections == 1
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/audio"):
                pass
    assert ws_mod._active_connections == 0
