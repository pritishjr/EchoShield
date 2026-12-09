from __future__ import annotations

import time

from pydantic import TypeAdapter

from app.api import websocket as ws_mod
from app.schemas.audio import AudioStreamMessage
from app.services import pipeline

_message_adapter = TypeAdapter(AudioStreamMessage)


def test_end_to_end_two_tier_cache_and_redaction(integration_env, wav_factory, monkeypatch) -> None:
    monkeypatch.setattr(ws_mod.settings, "API_KEY", "integration-secret")
    wav_chunk = wav_factory(freq_hz=440.0)
    headers = {"Authorization": "Bearer integration-secret"}

    with integration_env.client.websocket_connect(
        "/ws/audio?encoding=wav&language=en", headers=headers
    ) as ws:
        # 1. Cold miss -> worker runs, PII redacted, cached in Tier 1 & Tier 2
        ws.send_bytes(wav_chunk)
        m1 = _message_adapter.validate_python(ws.receive_json())
        assert m1.type == "transcript"
        assert m1.seq == 1
        assert m1.redacted_text == "My SSN is [REDACTED_SSN]"
        assert m1.redaction_count == 1
        assert m1.language == "en"
        assert m1.duration_ms > 0.0
        assert integration_env.model.call_count == 1
        # Wait briefly for the fire-and-forget Redis write task in the TestClient server loop.
        for _ in range(50):
            if integration_env.redis.store:
                break
            time.sleep(0.01)
        assert len(integration_env.redis.store) == 1
        assert "123-45-6789" not in next(iter(integration_env.redis.store.values()))

        # 2. Repeat chunk -> Tier 1 local cache hit (duration_ms == 0.0, worker not called)
        ws.send_bytes(wav_chunk)
        m2 = _message_adapter.validate_python(ws.receive_json())
        assert m2.type == "transcript"
        assert m2.seq == 2
        assert m2.duration_ms == 0.0
        assert integration_env.model.call_count == 1

    # 3. Flush Tier 1 -> new WebSocket hits Tier 2 Redis and promotes back to Tier 1
    pipeline._local_cache.clear()
    with integration_env.client.websocket_connect(
        "/ws/audio?encoding=wav&language=en", headers={"X-API-Key": "integration-secret"}
    ) as ws:
        ws.send_bytes(wav_chunk)
        m3 = _message_adapter.validate_python(ws.receive_json())
        assert m3.type == "transcript"
        assert m3.seq == 1
        assert m3.duration_ms == 0.0
        assert m3.redacted_text == "My SSN is [REDACTED_SSN]"
        assert integration_env.model.call_count == 1
        assert len(pipeline._local_cache) == 1


def test_end_to_end_redis_outage_degrades_gracefully(
    integration_env, pcm16_factory, monkeypatch
) -> None:
    monkeypatch.setattr(ws_mod.settings, "API_KEY", None)
    integration_env.redis.fail = True

    # Readiness reports degraded (HTTP 200) while pool is healthy and Redis is down
    ready = integration_env.client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json() == {"status": "degraded", "pool": "up", "redis": "down"}

    # WebSocket continues serving PCM16 speech and silence cleanly via worker + Tier 1
    with integration_env.client.websocket_connect(
        "/ws/audio?encoding=pcm16&sample_rate=16000"
    ) as ws:
        ws.send_bytes(pcm16_factory(amp=0.2))
        m1 = _message_adapter.validate_python(ws.receive_json())
        assert m1.type == "transcript"
        assert m1.is_silent is False
        assert m1.redacted_text == "My SSN is [REDACTED_SSN]"

        ws.send_bytes(pcm16_factory(amp=0.0))
        m2 = _message_adapter.validate_python(ws.receive_json())
        assert m2.type == "transcript"
        assert m2.is_silent is True
        assert m2.redacted_text == ""

    assert integration_env.client.get("/healthz").status_code == 200
    metrics_resp = integration_env.client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "echoshield_chunks_total" in metrics_resp.text
