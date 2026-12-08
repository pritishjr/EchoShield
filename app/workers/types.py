from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AudioEncoding = Literal["wav", "pcm16"]

MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000


@dataclass(frozen=True, slots=True)
class AudioConfig:
    encoding: AudioEncoding = "wav"
    sample_rate: int = 16000
    language: str | None = None


@dataclass(slots=True)
class TranscriptionResult:
    """Picklable worker output. Never carries unredacted PII across IPC."""

    redacted_text: str
    duration_ms: float
    language: str | None = None
    is_silent: bool = False
    redaction_count: int = 0


class AudioDecodeError(Exception):
    """Raised when an incoming audio chunk cannot be decoded or fails validation."""
