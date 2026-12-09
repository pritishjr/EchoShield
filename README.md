# EchoShield

Async, multi-core real-time audio transcription and zero-retention PII-redaction microservice built on FastAPI, `faster-whisper`, and Redis.

## Architecture

- **Single event-loop process (`uvicorn`)** handles WebSocket framing, auth, rate limiting, and cache lookups while offloading CPU-bound Whisper inference to a spawned, cgroup-aware `ProcessPoolExecutor`.
- **Zero-retention PII boundary:** Raw Whisper transcripts are redacted immediately inside the worker (`SSN`, Luhn-validated credit cards, email, phone, and API keys) and discarded before crossing IPC or entering any cache.
- **Two-tier cache:** In-process O(1) LRU+TTL `LocalCache` (Tier 1) backed by fail-open async Redis with a half-open circuit breaker (Tier 2). Cache keys automatically include encoding, sample rate, language, model, compute type, and a SHA-256 redaction ruleset hash.
- **Observability & $0 hosting:** Exposes `/healthz`, `/readyz`, and Prometheus `/metrics`, with a production Docker Compose overlay (`docker-compose.prod.yml`) adding Caddy auto-TLS and localhost-only Prometheus + Grafana for Oracle Cloud Always Free ARM64.

## Layout

- `app/main.py` — FastAPI factory (`create_app`), logging bootstrap, lifespan & router wiring.
- `app/api/websocket.py` — `/ws/audio` endpoint (API-key auth, query validation, `MAX_CONNECTIONS`, rate limit, `MAX_CHUNK_BYTES`, monotonic `seq`).
- `app/api/health.py` — `/healthz`, `/readyz`, and Prometheus `/metrics`.
- `app/services/pipeline.py` — Two-tier cache orchestration, pool `Semaphore` backpressure, timeouts, and background write draining.
- `app/workers/` — Shared types (`types.py`), cgroup-aware `ProcessPoolExecutor` (`pool.py`), worker initializer (`init_worker.py`), and WAV/PCM16 decode + RMS silence gate + transcription (`transcribe.py`).
- `app/redaction/patterns.py` — Deterministic sub-ms PII redactor (`redact_text`, `RULESET_VERSION`).
- `app/cache/` — SHA-256 audio hashing, Tier 1 `LocalCache`, and Tier 2 `redis_cache`.
- `deploy/` — Caddyfile, Prometheus config, auto-provisioned Grafana dashboard, OCI bootstrap script, and deployment runbook.

## Quick Start (Local)

Requires Python `3.12` and `uv` (plus `libsndfile1` on Linux).

```bash
uv sync --extra dev
make check      # ruff check + ruff format --check + pytest
make run        # uvicorn app.main:app --reload (http://127.0.0.1:8000)
make profile    # synthetic cold-vs-warm latency benchmark
```

Or with Docker Compose (app on `:8000` + bounded RAM-only Redis on `:6379`):

```bash
docker compose up --build
```

## WebSocket Contract (`/ws/audio`)

- **Query params:** `?encoding=wav` (default) or `?encoding=pcm16&sample_rate=16000` (`8000`–`48000`), optional `&language=en` (2–3 letter ISO code; defaults to auto-detect).
- **Auth:** When `API_KEY` is set, send `X-API-Key: <key>` or `Authorization: Bearer <key>` on the WebSocket handshake.
- **Request:** Binary audio frames (WAV container or raw little-endian PCM16, up to `MAX_CHUNK_BYTES`, max `60s` per chunk).
- **Response (JSON):**
  - Success: `{"type": "transcript", "seq": 1, "redacted_text": "...", "redaction_count": 1, "language": "en", "duration_ms": 142.3, "is_silent": false}`
  - Per-chunk error (socket stays open): `{"type": "error", "seq": 2, "code": "invalid_audio", "message": "could not decode audio chunk"}`

## Deploying for $0/month (OCI Always Free)

See [deploy/OCI_DEPLOY.md](deploy/OCI_DEPLOY.md) for the complete Oracle Cloud Always Free ARM64 setup, Caddy TLS, SSH-tunneled Grafana, and GitHub Actions auto-deploy guide.
