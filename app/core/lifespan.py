from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.cache.redis_cache import close_redis_client, create_redis_client
from app.core.config import settings
from app.services.pipeline import drain_background_tasks
from app.workers.pool import create_pool, shutdown_pool

logger = logging.getLogger("core.lifespan")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup: Redis -> worker pool (with rollback). Shutdown: pool -> drain tasks -> Redis."""
    logger.info("application startup: initializing shared resources")

    if not settings.API_KEY:
        logger.warning("API_KEY is not set — /ws/audio accepts unauthenticated connections")

    create_redis_client()
    try:
        create_pool()
    except Exception:
        logger.exception("worker pool failed to initialize — rolling back redis client")
        await close_redis_client()
        raise

    logger.info("application ready to accept connections")

    try:
        yield
    finally:
        logger.info("application shutdown: releasing shared resources")
        try:
            shutdown_pool()
        finally:
            try:
                await drain_background_tasks()
            finally:
                await close_redis_client()
        logger.info("shutdown complete")
