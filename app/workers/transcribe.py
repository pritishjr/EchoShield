from __future__ import annotations

import io
import logging
import time
from typing import Any

from app.core.config import settings
from app.redaction.patterns import redact_text
from app.workers.types import (
    MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    AudioConfig,
    AudioDecodeError,
    TranscriptionResult,
)

logger = logging.getLogger("worker.transcribe")

_TARGET_SAMPLE_RATE = 16000
_MAX_CHANNELS = 2
_MAX_CHUNK_DURATION_SECONDS = 60.0

_model: Any = None


def set_model(model: Any) -> None:
    global _model
    _model = model


def get_model() -> Any:
    return _model


def _decode_wav(audio_bytes: bytes) -> tuple[Any, int]:
    import soundfile

    if not audio_bytes:
        raise AudioDecodeError("empty audio chunk")
    try:
        # Validate header before decoding so compressed/forged payloads cannot blow up RAM.
        info = soundfile.info(io.BytesIO(audio_bytes))
    except Exception as exc:
        raise AudioDecodeError("invalid WAV audio payload") from exc

    if info.format != "WAV":
        raise AudioDecodeError(f"expected WAV container, got {info.format}")
    if not (1 <= info.channels <= _MAX_CHANNELS):
        raise AudioDecodeError(f"unsupported channel count: {info.channels}")
    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise AudioDecodeError(f"unsupported sample rate: {info.samplerate}")
    if info.frames <= 0:
        raise AudioDecodeError("decoded audio contains no samples")
    if info.frames / info.samplerate > _MAX_CHUNK_DURATION_SECONDS:
        raise AudioDecodeError("audio chunk exceeds max duration")

    try:
        audio, sample_rate = soundfile.read(
            io.BytesIO(audio_bytes), dtype="float32", always_2d=False
        )
    except Exception as exc:
        raise AudioDecodeError("invalid WAV audio payload") from exc
    return audio, int(sample_rate)


def _decode_pcm16(audio_bytes: bytes, sample_rate: int) -> tuple[Any, int]:
    import numpy as np

    if not audio_bytes:
        raise AudioDecodeError("empty audio chunk")
    if len(audio_bytes) % 2 != 0:
        raise AudioDecodeError("PCM16 payload must have an even byte length")

    pcm = np.frombuffer(audio_bytes, dtype="<i2")
    return pcm.astype(np.float32) / 32768.0, sample_rate


def _to_mono_16k(audio: Any, sample_rate: int) -> Any:
    import numpy as np

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        raise AudioDecodeError("decoded audio contains no samples")
    if not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
        raise AudioDecodeError(f"unsupported sample rate: {sample_rate}")
    if audio.size / sample_rate > _MAX_CHUNK_DURATION_SECONDS:
        raise AudioDecodeError("audio chunk exceeds max duration")
    if not np.isfinite(audio).all():
        raise AudioDecodeError("audio contains non-finite samples")
    if sample_rate == _TARGET_SAMPLE_RATE:
        return audio.astype(np.float32, copy=False)

    # shortcut: linear np.interp avoids scipy/soxr dependency;
    # upgrade to scipy.signal.resample_poly if ASR accuracy degrades on non-16kHz inputs
    target_len = max(1, int(round(audio.size * _TARGET_SAMPLE_RATE / sample_rate)))
    old_idx = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(new_idx, old_idx, audio).astype(np.float32)


def _is_silent(audio: Any, threshold: float) -> bool:
    import numpy as np

    if threshold <= 0.0:
        return False
    rms = float(np.sqrt(np.mean(audio * audio)))
    return rms < threshold


def transcribe_and_redact(
    audio_bytes: bytes,
    audio_cfg: AudioConfig | None = None,
    *,
    beam_size: int | None = None,
    vad_filter: bool | None = None,
    silence_rms_threshold: float | None = None,
) -> TranscriptionResult:
    """Decode, silence-gate, transcribe, and redact one chunk inside a worker process."""
    start = time.perf_counter()

    if _model is None:
        raise RuntimeError("worker has no model loaded")

    cfg = audio_cfg or AudioConfig(
        encoding="wav",
        sample_rate=settings.SAMPLING_RATE,
        language=settings.WHISPER_LANGUAGE,
    )

    if cfg.encoding == "wav":
        audio, sample_rate = _decode_wav(audio_bytes)
    elif cfg.encoding == "pcm16":
        audio, sample_rate = _decode_pcm16(audio_bytes, cfg.sample_rate)
    else:
        raise AudioDecodeError(f"unsupported encoding: {cfg.encoding}")

    audio_16k = _to_mono_16k(audio, sample_rate)
    threshold = (
        settings.SILENCE_RMS_THRESHOLD
        if silence_rms_threshold is None
        else silence_rms_threshold
    )
    if _is_silent(audio_16k, threshold):
        return TranscriptionResult(
            redacted_text="",
            duration_ms=(time.perf_counter() - start) * 1000,
            language=None,
            is_silent=True,
            redaction_count=0,
        )

    segments, info = _model.transcribe(
        audio_16k,
        language=cfg.language,
        beam_size=settings.BEAM_SIZE if beam_size is None else beam_size,
        vad_filter=settings.VAD_FILTER if vad_filter is None else vad_filter,
    )
    raw_text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
    redacted = redact_text(raw_text)
    del raw_text  # zero-retention: discard raw PII immediately inside the worker

    return TranscriptionResult(
        redacted_text=redacted.text,
        duration_ms=(time.perf_counter() - start) * 1000,
        language=getattr(info, "language", None),
        is_silent=False,
        redaction_count=redacted.count,
    )
