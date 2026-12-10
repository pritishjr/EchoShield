"""Stream your local microphone to EchoShield, splitting on natural speech pauses.

Usage (no extra repo deps required):
    uv run --with sounddevice python scripts/mic_client.py
    uv run --with sounddevice python scripts/mic_client.py \
        --url wss://echoshield.duckdns.org/ws/audio --api-key "$API_KEY"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import deque

import numpy as np
import websockets


def _frame_rms(pcm16_bytes: bytes) -> float:
    samples = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


class UtteranceSegmenter:
    """Buffers 100ms PCM16 frames while speaking and emits one utterance on a pause."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        rms_threshold: float = 0.012,
        pause_seconds: float = 0.7,
        max_seconds: float = 15.0,
    ) -> None:
        self._rms_threshold = rms_threshold
        self._pause_frames = max(1, round(pause_seconds * 10))
        self._max_bytes = max(1, int(sample_rate * max_seconds)) * 2
        self._preroll: deque[bytes] = deque(maxlen=3)
        self._buf = bytearray()
        self._in_speech = False
        self._speech_frames = 0
        self._silent_frames = 0

    def push(self, frame: bytes) -> bytes | None:
        is_voice = _frame_rms(frame) >= self._rms_threshold

        if not self._in_speech:
            self._preroll.append(frame)
            if is_voice:
                self._in_speech = True
                self._buf = bytearray(b"".join(self._preroll))
                self._preroll.clear()
                self._speech_frames = 1
                self._silent_frames = 0
            return None

        self._buf.extend(frame)
        if is_voice:
            self._speech_frames += 1
            self._silent_frames = 0
        else:
            self._silent_frames += 1

        if self._silent_frames >= self._pause_frames or len(self._buf) >= self._max_bytes:
            chunk = bytes(self._buf) if self._speech_frames >= 2 else None
            self._buf.clear()
            self._preroll.clear()
            self._in_speech = False
            self._speech_frames = 0
            self._silent_frames = 0
            return chunk
        return None


async def _stream_mic(
    url: str,
    api_key: str | None,
    sample_rate: int,
    language: str,
    rms_threshold: float,
    pause_seconds: float,
    max_seconds: float,
) -> None:
    try:
        import sounddevice as sd
    except ImportError:
        print(
            "Run with sounddevice: uv run --with sounddevice python scripts/mic_client.py",
            file=sys.stderr,
        )
        raise SystemExit(1) from None

    sep = "&" if "?" in url else "?"
    ws_url = f"{url}{sep}encoding=pcm16&sample_rate={sample_rate}&language={language}"
    headers = {"X-API-Key": api_key} if api_key else None
    segmenter = UtteranceSegmenter(
        sample_rate=sample_rate,
        rms_threshold=rms_threshold,
        pause_seconds=pause_seconds,
        max_seconds=max_seconds,
    )

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=128)

    def _enqueue(data: bytes) -> None:
        try:
            queue.put_nowait(data)
        except asyncio.QueueFull:
            pass

    def _audio_cb(indata, _frames, _time_info, status) -> None:
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        loop.call_soon_threadsafe(_enqueue, bytes(indata))

    async with websockets.connect(ws_url, additional_headers=headers) as ws:
        print(
            f"Connected to {ws_url} — speak a sentence and pause (~{pause_seconds}s) "
            f"(Ctrl+C to stop)..."
        )
        with sd.RawInputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=sample_rate // 10,
            callback=_audio_cb,
        ):
            while True:
                chunk = segmenter.push(await queue.get())
                if chunk is None:
                    continue

                await ws.send(chunk)
                msg = json.loads(await ws.recv())
                if msg.get("type") == "error":
                    print(f"[seq {msg['seq']}] ERROR ({msg['code']}): {msg['message']}")
                elif msg.get("is_silent"):
                    print(f"[seq {msg['seq']}] (silent)")
                else:
                    print(
                        f"[seq {msg['seq']}] ({msg['duration_ms']:.0f}ms, "
                        f"redacted={msg['redaction_count']}) {msg['redacted_text']}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live microphone client for EchoShield")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/audio")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--language", default="en")
    parser.add_argument("--rms-threshold", type=float, default=0.012)
    parser.add_argument("--pause-seconds", type=float, default=0.7)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    args = parser.parse_args()
    try:
        asyncio.run(
            _stream_mic(
                args.url,
                args.api_key,
                args.sample_rate,
                args.language,
                args.rms_threshold,
                args.pause_seconds,
                args.max_seconds,
            )
        )
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
