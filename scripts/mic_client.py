"""Stream your local microphone in real time to EchoShield over WebSocket.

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

import websockets


async def _stream_mic(
    url: str,
    api_key: str | None,
    chunk_seconds: float,
    sample_rate: int,
    language: str,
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
    bytes_per_chunk = max(1, int(sample_rate * chunk_seconds)) * 2

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)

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
        print(f"Connected to {ws_url} — speak into your mic (Ctrl+C to stop)...")
        buf = bytearray()
        with sd.RawInputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=sample_rate // 10,
            callback=_audio_cb,
        ):
            while True:
                buf.extend(await queue.get())
                if len(buf) < bytes_per_chunk:
                    continue
                chunk = bytes(buf[:bytes_per_chunk])
                del buf[:bytes_per_chunk]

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
    parser.add_argument("--chunk-seconds", type=float, default=4.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--language", default="en")
    args = parser.parse_args()
    try:
        asyncio.run(
            _stream_mic(args.url, args.api_key, args.chunk_seconds, args.sample_rate, args.language)
        )
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
