from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.workers.types import TranscriptionResult


class TranscriptResponse(BaseModel):
    """Client-facing wire format for a processed audio chunk."""

    type: Literal["transcript"] = "transcript"
    seq: int
    redacted_text: str
    redaction_count: int
    language: str | None
    duration_ms: float
    is_silent: bool

    @classmethod
    def from_result(cls, result: TranscriptionResult, *, seq: int) -> TranscriptResponse:
        return cls(
            seq=seq,
            redacted_text=result.redacted_text,
            redaction_count=result.redaction_count,
            language=result.language,
            duration_ms=result.duration_ms,
            is_silent=result.is_silent,
        )


class ErrorResponse(BaseModel):
    """Client-facing wire format for a per-chunk error (connection stays open)."""

    type: Literal["error"] = "error"
    seq: int
    code: str
    message: str


AudioStreamMessage = Annotated[
    TranscriptResponse | ErrorResponse,
    Field(discriminator="type"),
]
