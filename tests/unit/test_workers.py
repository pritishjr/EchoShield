from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from app.workers import pool as worker_pool
from app.workers import transcribe
from app.workers.types import AudioConfig, AudioDecodeError, TranscriptionResult


class _StubModel:
    def __init__(self, text: str = "My SSN is 123-45-6789", language: str = "en") -> None:
        self.text = text
        self.language = language
        self.calls: list[dict] = []

    def transcribe(self, audio, *, language=None, beam_size=1, vad_filter=False):
        self.calls.append(
            {
                "len": len(audio),
                "language": language,
                "beam_size": beam_size,
                "vad_filter": vad_filter,
            }
        )
        return [SimpleNamespace(text=self.text)], SimpleNamespace(language=self.language)


def test_transcribe_wav_and_redact_zero_retention(wav_factory) -> None:
    stub = _StubModel()
    transcribe.set_model(stub)
    try:
        # 48 kHz stereo WAV exercises downmix + resample to 16 kHz (~4000 samples for 0.25s)
        wav = wav_factory(sample_rate=48000, duration_s=0.25, channels=2)
        result = transcribe.transcribe_and_redact(wav, AudioConfig(encoding="wav", language="en"))
    finally:
        transcribe.set_model(None)

    assert isinstance(result, TranscriptionResult)
    assert not hasattr(result, "raw_text")
    assert result.redacted_text == "My SSN is [REDACTED_SSN]"
    assert result.redaction_count == 1
    assert result.language == "en"
    assert result.is_silent is False
    assert abs(stub.calls[0]["len"] - 4000) <= 2


def test_transcribe_pcm16_speech_and_silence_gate(pcm16_factory) -> None:
    stub = _StubModel(text="Call (415)555-2671")
    transcribe.set_model(stub)
    try:
        speech = transcribe.transcribe_and_redact(
            pcm16_factory(amp=0.2, sample_rate=8000, duration_s=0.25),
            AudioConfig(encoding="pcm16", sample_rate=8000),
        )
        silent = transcribe.transcribe_and_redact(
            pcm16_factory(amp=0.0, duration_s=0.25),
            AudioConfig(encoding="pcm16", sample_rate=16000),
        )
    finally:
        transcribe.set_model(None)

    assert speech.is_silent is False
    assert speech.redacted_text == "Call [REDACTED_PHONE]"
    assert speech.redaction_count == 1
    assert abs(stub.calls[0]["len"] - 4000) <= 2

    assert silent.is_silent is True
    assert silent.redacted_text == ""
    assert silent.redaction_count == 0
    assert len(stub.calls) == 1


def test_transcribe_rejects_forged_wav_flac_and_nan() -> None:
    buf_1hz = io.BytesIO()
    soundfile.write(buf_1hz, np.ones(100, dtype=np.float32), 1, format="WAV", subtype="PCM_16")

    buf_flac = io.BytesIO()
    soundfile.write(buf_flac, np.zeros(16000, dtype=np.float32), 16000, format="FLAC")

    buf_nan = io.BytesIO()
    soundfile.write(
        buf_nan,
        np.array([float("nan")] * 100, dtype=np.float32),
        16000,
        format="WAV",
        subtype="FLOAT",
    )

    transcribe.set_model(_StubModel())
    try:
        with pytest.raises(AudioDecodeError, match="unsupported sample rate"):
            transcribe.transcribe_and_redact(buf_1hz.getvalue(), AudioConfig(encoding="wav"))
        with pytest.raises(AudioDecodeError, match="expected WAV"):
            transcribe.transcribe_and_redact(buf_flac.getvalue(), AudioConfig(encoding="wav"))
        with pytest.raises(AudioDecodeError, match="non-finite"):
            transcribe.transcribe_and_redact(buf_nan.getvalue(), AudioConfig(encoding="wav"))
    finally:
        transcribe.set_model(None)


def test_transcribe_raises_decode_errors_and_missing_model() -> None:
    transcribe.set_model(None)
    with pytest.raises(RuntimeError, match="no model loaded"):
        transcribe.transcribe_and_redact(b"\x00\x00")

    transcribe.set_model(_StubModel())
    try:
        with pytest.raises(AudioDecodeError):
            transcribe.transcribe_and_redact(b"not-a-wav", AudioConfig(encoding="wav"))
        with pytest.raises(AudioDecodeError):
            transcribe.transcribe_and_redact(b"\x01\x02\x03", AudioConfig(encoding="pcm16"))
        with pytest.raises(AudioDecodeError):
            transcribe.transcribe_and_redact(b"", AudioConfig(encoding="pcm16"))
    finally:
        transcribe.set_model(None)


def test_cgroup_cpu_limit_and_worker_count_resolution(tmp_path, monkeypatch) -> None:
    v2 = tmp_path / "cpu.max"
    v2.write_text("200000 100000\n", encoding="utf-8")
    assert worker_pool._cgroup_cpu_limit(v2_path=v2) == 2

    v2.write_text("max 100000\n", encoding="utf-8")
    assert (
        worker_pool._cgroup_cpu_limit(
            v2_path=v2, v1_quota_path=tmp_path / "missing", v1_period_path=tmp_path / "missing"
        )
        is None
    )

    monkeypatch.setattr(worker_pool.settings, "POOL_WORKERS", None)
    monkeypatch.setattr(worker_pool.settings, "CPU_THREADS", None)
    monkeypatch.setattr(worker_pool.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(worker_pool, "_cgroup_cpu_limit", lambda: 8)
    assert worker_pool._resolve_cpu_threads() == 2
    assert worker_pool._resolve_worker_count() == 3

    monkeypatch.setattr(worker_pool, "_cgroup_cpu_limit", lambda: 2)
    assert worker_pool._resolve_cpu_threads() == 1
    assert worker_pool._resolve_worker_count() == 1

    monkeypatch.setattr(worker_pool, "_cgroup_cpu_limit", lambda: 8)
    monkeypatch.setattr(worker_pool.settings, "CPU_THREADS", 4)
    assert worker_pool._resolve_cpu_threads() == 4
    assert worker_pool._resolve_worker_count() == 1

    monkeypatch.setattr(worker_pool.settings, "POOL_WORKERS", 2)
    assert worker_pool._resolve_worker_count() == 2


def test_create_pool_resets_singleton_if_warmup_fails(monkeypatch) -> None:
    shutdown_called = False

    class _FakePool:
        def __init__(self, **_kwargs) -> None:
            pass

        def shutdown(self, **_kwargs) -> None:
            nonlocal shutdown_called
            shutdown_called = True

    monkeypatch.setattr(worker_pool, "_pool", None)
    monkeypatch.setattr(worker_pool, "_resolve_worker_count", lambda: 1)
    monkeypatch.setattr(worker_pool, "_resolve_cpu_threads", lambda: 2)
    monkeypatch.setattr(worker_pool, "_resolve_model_path", lambda name: name)
    monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", _FakePool)
    monkeypatch.setattr(
        worker_pool, "_warm_up_workers", lambda _p, _n: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    with pytest.raises(RuntimeError, match="boom"):
        worker_pool.create_pool()

    assert shutdown_called is True
    assert worker_pool._pool is None


def test_resolve_model_path_prefers_local_cache(monkeypatch, tmp_path) -> None:
    # Existing local directory short-circuits without touching faster_whisper
    assert worker_pool._resolve_model_path(str(tmp_path)) == str(tmp_path)

    import faster_whisper.utils as fw_utils

    calls: list[tuple[str, bool]] = []

    def fake_download(name: str, *, local_files_only: bool = False) -> str:
        calls.append((name, local_files_only))
        if local_files_only:
            raise FileNotFoundError("not cached")
        return "/cached/base"

    monkeypatch.setattr(fw_utils, "download_model", fake_download)
    assert worker_pool._resolve_model_path("base") == "/cached/base"
    assert calls == [("base", True), ("base", False)]
