from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

ACTIVE_CONNECTIONS = Gauge(
    "echoshield_active_connections",
    "Currently open WebSocket connections",
)
CHUNKS_TOTAL = Counter(
    "echoshield_chunks_total",
    "Total audio chunks processed",
    ["status", "source"],
)
REDACTIONS_TOTAL = Counter(
    "echoshield_redactions_total",
    "Total PII items redacted",
)
CHUNK_DURATION_SECONDS = Histogram(
    "echoshield_chunk_duration_seconds",
    "End-to-end chunk processing duration in seconds",
    buckets=(0.005, 0.025, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0),
)
WS_REJECTIONS_TOTAL = Counter(
    "echoshield_ws_rejections_total",
    "Rejected WebSocket handshakes or frames",
    ["reason"],
)
