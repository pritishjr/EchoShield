from __future__ import annotations

import logging
import sys
from contextvars import ContextVar

connection_id_var: ContextVar[str] = ContextVar("connection_id", default="-")


class _ConnectionIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.connection_id = connection_id_var.get()
        return True


def setup_logging(log_level: str | int = "INFO") -> logging.Logger:
    """Configure the root logger so all module loggers inherit the PID/CID format."""
    root = logging.getLogger()
    root.setLevel(log_level)

    if root.hasHandlers():
        root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(log_level)
    handler.addFilter(_ConnectionIdFilter())
    handler.setFormatter(
        logging.Formatter(
            fmt=(
                "%(asctime)s | %(levelname)-8s | PID:%(process)d | "
                "CID:%(connection_id)s | %(name)s | %(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(handler)

    logging.getLogger("multipart").setLevel(logging.WARNING)
    logging.getLogger("passlib").setLevel(logging.WARNING)
    return root
