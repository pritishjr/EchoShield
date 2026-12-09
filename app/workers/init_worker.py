from __future__ import annotations

import os

# Cap BLAS/OpenMP threads before faster_whisper/numpy are imported to avoid CPU oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import logging  # noqa: E402

from app.core._logging import setup_logging  # noqa: E402

logger = logging.getLogger("worker.init")


def init_worker(
    model_name: str,
    device: str,
    compute_type: str,
    log_level: str = "INFO",
) -> None:
    """ProcessPoolExecutor initializer: configure logging and load Whisper once per worker."""
    setup_logging(log_level=log_level)
    pid = os.getpid()
    logger.info(
        "worker %s: loading model '%s' (device=%s, compute_type=%s)",
        pid,
        model_name,
        device,
        compute_type,
    )

    try:
        # Imported lazily so the parent event-loop process never imports faster_whisper.
        from faster_whisper import WhisperModel

        from app.workers import transcribe

        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
        transcribe.set_model(model)
    except Exception:
        logger.exception("worker %s: model load failed — exiting", pid)
        raise

    logger.info("worker %s: model ready, standing by for tasks", pid)
