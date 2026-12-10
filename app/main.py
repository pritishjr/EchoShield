"""
app/main.py

Application entry point. The only file that imports EVERY other
top-level piece (config, logging, lifespan, routers) purely to wire
them together — it contains no business logic of its own, matching
the same "thin" discipline applied to api/websocket.py.

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from app.core._logging import setup_logging
from app.core.config import settings

setup_logging(log_level=settings.LOG_LEVEL)

from fastapi import FastAPI  # noqa: E402

from app.api.health import router as health_router  # noqa: E402
from app.api.websocket import router as websocket_router  # noqa: E402
from app.core.lifespan import lifespan  # noqa: E402


def create_app() -> FastAPI:
    """
    Builds a fresh FastAPI instance.
    """
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(websocket_router)
    return app


# What `uvicorn app.main:app` actually imports and serves.
app = create_app()
