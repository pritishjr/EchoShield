from __future__ import annotations

import logging
import os

from app.core._logging import setup_logging

logger = logging.getLogger("worker.init")


def init_worker(
    model_name: str,
    device: str,
    compute_type: str,
    log_level: str = "INFO",
    cpu_threads: int = 2,
) -> None:
    """ProcessPoolExecutor initializer: configure logging and load Whisper once per worker."""
    # Cap BLAS/OpenMP threads before importing faster_whisper/numpy to avoid CPU oversubscription.
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)

    setup_logging(log_level=log_level)
    pid = os.getpid()
    logger.info(
        "worker %s: loading model '%s' (device=%s, compute_type=%s, cpu_threads=%d)",
        pid,
        model_name,
        device,
        compute_type,
        cpu_threads,
    )

    try:
        # Imported lazily so the parent event-loop process never imports faster_whisper.
        from faster_whisper import WhisperModel

        from app.workers import transcribe

        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            local_files_only=True,
        )
        transcribe.set_model(model)
    except Exception:
        logger.exception("worker %s: model load failed — exiting", pid)
        raise

    logger.info("worker %s: model ready, standing by for tasks", pid)
