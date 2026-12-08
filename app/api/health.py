from __future__ import annotations

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.cache.redis_cache import ping_redis
from app.workers import pool

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe: verifies the event loop is accepting HTTP requests."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz() -> JSONResponse:
    """Readiness probe: requires a live worker pool; reports Redis up/degraded/disabled."""
    try:
        executor = pool.get_pool()
        pool_ok = not bool(getattr(executor, "_broken", False))
    except RuntimeError:
        pool_ok = False

    try:
        redis_status = await ping_redis()
    except RuntimeError:
        redis_status = "down"

    if not pool_ok:
        return JSONResponse(
            {"status": "unready", "pool": "down", "redis": redis_status},
            status_code=503,
        )

    status = "ok" if redis_status in ("up", "disabled") else "degraded"
    return JSONResponse(
        {"status": status, "pool": "up", "redis": redis_status},
        status_code=200,
    )


@router.get("/metrics")
async def metrics() -> Response:
    """Prometheus text exposition endpoint (blocked publicly by Caddy in production)."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
