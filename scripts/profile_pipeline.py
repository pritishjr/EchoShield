"""Benchmark EchoShield chunk pipeline latency and cache speedup.

Usage:
    uv run python scripts/profile_pipeline.py --mode stub --chunks 50 --unique 10
    uv run python scripts/profile_pipeline.py --mode real --chunks 10 --unique 3
"""

from __future__ import annotations

import argparse
import asyncio
import io
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import soundfile

from app.cache import redis_cache
from app.core.config import settings
from app.services import pipeline
from app.workers import pool as worker_pool
from app.workers import transcribe
from app.workers.types import AudioConfig


def _generate_wav(freq_hz: float, duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    t = np.linspace(
        0.0, duration_s, int(sample_rate * duration_s), endpoint=False, dtype=np.float32
    )
    wave = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    soundfile.write(buf, wave, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _StubModel:
    def transcribe(self, audio, *, language=None, beam_size=1, vad_filter=False):
        return (
            [SimpleNamespace(text="Customer SSN 123-45-6789 card 4532 0151 1283 0366")],
            SimpleNamespace(language=language or "en"),
        )


def _summarize(label: str, latencies_ms: list[float], wall_s: float) -> None:
    ordered = sorted(latencies_ms)
    p50 = statistics.median(ordered)
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    mean = statistics.fmean(ordered)
    throughput = len(ordered) / wall_s if wall_s > 0 else 0.0
    print(
        f"{label:<18} n={len(ordered):<4d} mean={mean:7.2f}ms  "
        f"p50={p50:7.2f}ms  p95={p95:7.2f}ms  rps={throughput:7.1f}/s"
    )


async def _run_benchmark(mode: str, total_chunks: int, unique_chunks: int) -> None:
    pipeline._local_cache.clear()
    pipeline._pool_semaphore = None
    cfg = AudioConfig(encoding="wav", sample_rate=16000, language="en")
    samples = [_generate_wav(300.0 + i * 25.0) for i in range(unique_chunks)]
    workload = [samples[i % unique_chunks] for i in range(total_chunks)]

    # Run Tier 1 only during local profiling so no live Redis server is required.
    original_redis_url = settings.REDIS_URL
    settings.REDIS_URL = ""
    redis_cache.create_redis_client()

    executor: ThreadPoolExecutor | None = None
    orig_get_pool = worker_pool.get_pool
    try:
        if mode == "stub":
            transcribe.set_model(_StubModel())
            executor = ThreadPoolExecutor(max_workers=2)
            worker_pool.get_pool = lambda: executor  # type: ignore[assignment]
        else:
            worker_pool.create_pool()

        # Pass 1: cold unique chunks (worker compute)
        cold_latencies: list[float] = []
        t0 = time.perf_counter()
        for chunk in samples:
            s = time.perf_counter()
            await pipeline.process_chunk(chunk, cfg)
            cold_latencies.append((time.perf_counter() - s) * 1000)
        cold_wall = time.perf_counter() - t0

        # Pass 2: warm Tier 1 cache replay across full workload
        warm_latencies: list[float] = []
        t1 = time.perf_counter()
        for chunk in workload:
            s = time.perf_counter()
            await pipeline.process_chunk(chunk, cfg)
            warm_latencies.append((time.perf_counter() - s) * 1000)
        warm_wall = time.perf_counter() - t1

        print(f"EchoShield benchmark (mode={mode}, unique={unique_chunks}, total={total_chunks})")
        _summarize("cold (worker)", cold_latencies, cold_wall)
        _summarize("warm (tier1)", warm_latencies, warm_wall)
    finally:
        await pipeline.drain_background_tasks()
        await redis_cache.close_redis_client()
        settings.REDIS_URL = original_redis_url
        if mode == "stub":
            worker_pool.get_pool = orig_get_pool
            transcribe.set_model(None)
            if executor is not None:
                executor.shutdown(wait=True)
        else:
            worker_pool.shutdown_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile the EchoShield pipeline")
    parser.add_argument("--mode", choices=("stub", "real"), default="stub")
    parser.add_argument("--chunks", type=int, default=50)
    parser.add_argument("--unique", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(_run_benchmark(args.mode, max(1, args.chunks), max(1, args.unique)))


if __name__ == "__main__":
    main()
