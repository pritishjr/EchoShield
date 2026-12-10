from __future__ import annotations

import asyncio
import hmac
import logging
import re
import time
import uuid
from collections import deque

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core._logging import connection_id_var
from app.core.config import settings
from app.core.metrics import (
    ACTIVE_CONNECTIONS,
    CHUNK_DURATION_SECONDS,
    WS_REJECTIONS_TOTAL,
)
from app.schemas.audio import ErrorResponse, TranscriptResponse
from app.services.pipeline import PipelineError, process_chunk
from app.workers.types import MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, AudioConfig

logger = logging.getLogger("api.websocket")

router = APIRouter()

_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}$")
_active_connections: int = 0


def _extract_api_key(websocket: WebSocket) -> str | None:
    if api_key := websocket.headers.get("x-api-key", "").strip():
        return api_key
    auth = websocket.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def _parse_audio_config(websocket: WebSocket) -> AudioConfig | None:
    encoding = websocket.query_params.get("encoding", "wav").strip().lower()
    if encoding not in ("wav", "pcm16"):
        return None

    sr_raw = websocket.query_params.get("sample_rate")
    if sr_raw is None or not sr_raw.strip():
        sample_rate = settings.SAMPLING_RATE
    else:
        try:
            sample_rate = int(sr_raw)
        except ValueError:
            return None
        if not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
            return None

    lang_raw = websocket.query_params.get("language")
    if lang_raw is None or not lang_raw.strip():
        language = settings.WHISPER_LANGUAGE
    else:
        language = lang_raw.strip().lower()
        if not _LANGUAGE_RE.fullmatch(language):
            return None

    return AudioConfig(
        encoding=encoding,  # type: ignore[arg-type]
        sample_rate=sample_rate,
        language=language,
    )


@router.websocket("/ws/audio")
async def audio_websocket_stream(websocket: WebSocket) -> None:
    global _active_connections

    if settings.API_KEY:
        provided = _extract_api_key(websocket) or ""
        if not hmac.compare_digest(provided.encode("utf-8"), settings.API_KEY.encode("utf-8")):
            WS_REJECTIONS_TOTAL.labels(reason="unauthorized").inc()
            logger.warning("rejected unauthorized websocket handshake")
            await websocket.close(code=1008, reason="unauthorized")
            return

    audio_cfg = _parse_audio_config(websocket)
    if audio_cfg is None:
        WS_REJECTIONS_TOTAL.labels(reason="invalid_params").inc()
        logger.warning("rejected websocket with invalid audio query parameters")
        await websocket.close(code=1008, reason="invalid audio parameters")
        return

    if _active_connections >= settings.MAX_CONNECTIONS:
        WS_REJECTIONS_TOTAL.labels(reason="max_connections").inc()
        logger.warning("rejected websocket: max connections (%d) reached", settings.MAX_CONNECTIONS)
        await websocket.close(code=1013, reason="server busy")
        return

    # Reserve connection slot before awaiting accept() so concurrent handshakes cannot race.
    _active_connections += 1
    ACTIVE_CONNECTIONS.inc()
    cid_token = connection_id_var.set(uuid.uuid4().hex[:12])
    seq = 0
    chunk_times: deque[float] = deque()

    try:
        await websocket.accept()
        logger.info(
            "connection accepted (encoding=%s sample_rate=%d language=%s)",
            audio_cfg.encoding,
            audio_cfg.sample_rate,
            audio_cfg.language or "auto",
        )

        while True:
            try:
                audio_bytes = await asyncio.wait_for(
                    websocket.receive_bytes(),
                    timeout=settings.WS_IDLE_TIMEOUT_SECONDS,
                )
                is_binary = True
            except TimeoutError:
                logger.info("closing idle websocket after %.1fs", settings.WS_IDLE_TIMEOUT_SECONDS)
                await websocket.close(code=1000, reason="idle timeout")
                break
            except KeyError:
                audio_bytes = b""
                is_binary = False

            seq += 1

            now = time.monotonic()
            cutoff = now - 60.0
            while chunk_times and chunk_times[0] < cutoff:
                chunk_times.popleft()
            if len(chunk_times) >= settings.RATE_LIMIT_CHUNKS_PER_MINUTE:
                WS_REJECTIONS_TOTAL.labels(reason="rate_limited").inc()
                logger.warning("rate limit exceeded on connection")
                await websocket.send_json(
                    ErrorResponse(
                        seq=seq,
                        code="rate_limited",
                        message="rate limit exceeded",
                    ).model_dump()
                )
                continue
            chunk_times.append(now)

            if not is_binary:
                logger.warning("received non-binary frame")
                await websocket.send_json(
                    ErrorResponse(
                        seq=seq,
                        code="invalid_frame",
                        message="binary audio frame required",
                    ).model_dump()
                )
                continue

            if len(audio_bytes) > settings.MAX_CHUNK_BYTES:
                WS_REJECTIONS_TOTAL.labels(reason="payload_too_large").inc()
                logger.warning(
                    "rejected oversized chunk: %d > %d bytes",
                    len(audio_bytes),
                    settings.MAX_CHUNK_BYTES,
                )
                await websocket.send_json(
                    ErrorResponse(
                        seq=seq,
                        code="payload_too_large",
                        message="audio chunk exceeds maximum size",
                    ).model_dump()
                )
                continue

            started = time.perf_counter()
            try:
                result = await process_chunk(audio_bytes, audio_cfg)
            except PipelineError as exc:
                CHUNK_DURATION_SECONDS.observe(time.perf_counter() - started)
                logger.warning("chunk %d failed (%s): %s", seq, exc.code, exc)
                await websocket.send_json(
                    ErrorResponse(seq=seq, code=exc.code, message=str(exc)).model_dump()
                )
                continue

            CHUNK_DURATION_SECONDS.observe(time.perf_counter() - started)
            response = TranscriptResponse.from_result(result, seq=seq)
            await websocket.send_json(response.model_dump())

    except WebSocketDisconnect:
        logger.info("client disconnected")

    except Exception:
        logger.exception("unexpected error on websocket connection — closing")
        try:
            await websocket.close(code=1011)
        except Exception:
            logger.exception("failed to cleanly close websocket after prior error")

    finally:
        connection_id_var.reset(cid_token)
        _active_connections -= 1
        ACTIVE_CONNECTIONS.dec()
