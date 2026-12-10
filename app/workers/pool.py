from __future__ import annotations

import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from app.core.config import settings
from app.workers.init_worker import init_worker

logger = logging.getLogger("worker.pool")

_pool: ProcessPoolExecutor | None = None


def create_pool() -> ProcessPoolExecutor:
    """Build and eagerly warm up the single process-wide ProcessPoolExecutor."""
    global _pool
    if _pool is not None:
        raise RuntimeError(
            "create_pool() called but a pool already exists — "
            "the executor must be created exactly once, at startup."
        )

    worker_count = _resolve_worker_count()
    cpu_threads = _resolve_cpu_threads()
    model_path = _resolve_model_path(settings.MODEL_NAME)
    # Explicit spawn avoids fork-after-threads deadlocks and remains CUDA-safe.
    mp_context = multiprocessing.get_context("spawn")

    logger.info(
        "creating process pool: workers=%d cpu_threads=%d model=%s device=%s compute_type=%s",
        worker_count,
        cpu_threads,
        settings.MODEL_NAME,
        settings.DEVICE,
        settings.COMPUTE_TYPE,
    )

    _pool = ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=mp_context,
        initializer=init_worker,
        initargs=(
            model_path,
            settings.DEVICE,
            settings.COMPUTE_TYPE,
            settings.LOG_LEVEL,
            cpu_threads,
        ),
    )

    try:
        _warm_up_workers(_pool, worker_count)
    except Exception:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None
        raise

    logger.info("process pool ready: %d workers initialized", worker_count)
    return _pool


def get_pool() -> ProcessPoolExecutor:
    if _pool is None:
        raise RuntimeError(
            "get_pool() called before create_pool() — has app startup finished running?"
        )
    return _pool


def shutdown_pool() -> None:
    global _pool
    if _pool is None:
        logger.warning("shutdown_pool() called but no pool exists — no-op")
        return

    logger.info("shutting down process pool")
    _pool.shutdown(wait=True, cancel_futures=True)
    _pool = None


def _cgroup_cpu_limit(
    v2_path: Path = Path("/sys/fs/cgroup/cpu.max"),
    v1_quota_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    v1_period_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
) -> int | None:
    """Read container CPU quota on Linux cgroup v2/v1 so we never overspawn workers."""
    try:
        if v2_path.is_file():
            parts = v2_path.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, quota // period)
        if v1_quota_path.is_file() and v1_period_path.is_file():
            quota = int(v1_quota_path.read_text(encoding="utf-8").strip())
            period = int(v1_period_path.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError):
        return None
    return None


def _resolve_model_path(model_name: str) -> str:
    """Resolve/download the model once before spawning workers so N workers skip HF requests."""
    if Path(model_name).is_dir():
        return model_name
    from faster_whisper.utils import download_model

    try:
        return download_model(model_name, local_files_only=True)
    except Exception:
        logger.info("model '%s' not cached locally — downloading once before spawning", model_name)
        return download_model(model_name)


def _effective_cpus() -> int:
    host_cpus = os.cpu_count() or 2
    cgroup_cpus = _cgroup_cpu_limit()
    return min(host_cpus, cgroup_cpus) if cgroup_cpus is not None else host_cpus


def _resolve_cpu_threads() -> int:
    if settings.CPU_THREADS is not None:
        return max(1, settings.CPU_THREADS)
    return 2 if _effective_cpus() >= 3 else 1


def _resolve_worker_count() -> int:
    if settings.POOL_WORKERS is not None:
        return max(1, settings.POOL_WORKERS)
    return max(1, (_effective_cpus() - 1) // _resolve_cpu_threads())


def _warm_up_workers(pool: ProcessPoolExecutor, worker_count: int) -> None:
    seen_pids: set[int] = set()
    for _ in range(5):
        futures = [pool.submit(_noop) for _ in range(worker_count)]
        seen_pids.update(future.result() for future in futures)
        if len(seen_pids) >= worker_count:
            break


def _noop() -> int:
    # Short pause lets idle sibling workers claim concurrent warm-up tasks.
    time.sleep(0.1)
    return os.getpid()
