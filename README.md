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
- `scripts/` — Live microphone client (`mic_client.py`) and pipeline profiler (`profile_pipeline.py`).
- `RESULTS.md` — Local Apple M1 / ARM64 Docker latency, Redis cache, concurrency, and redaction benchmarks.

## Quick Start

> **Note:** Run **either** Docker **or** native `make run` at a time — both listen on port `8000`.

### Option A — Docker (recommended, includes Redis)

```bash
git clone https://github.com/pritishjr/EchoShield.git
cd EchoShield
cp .env.example .env          # optional: defaults work out of the box
docker compose up -d --build
curl http://127.0.0.1:8000/readyz
# {"status":"ok","pool":"up","redis":"up"}
```

To stop: `docker compose down`

### Option B — Local Python (`uv`)

Requires Python `3.12` and `uv` (plus `libsndfile1` on Linux):

```bash
uv sync --extra dev
make run        # starts uvicorn on http://127.0.0.1:8000
```

*(If Redis is not running locally, EchoShield fails open to its Tier 1 in-memory cache automatically.)*

## Test Live with Your Microphone

With the server running, stream your local microphone (utterances split automatically on speech pauses):

```bash
uv run --with sounddevice python scripts/mic_client.py
```

Try saying an email, phone number, SSN, or credit card number — transcripts print in your terminal with `[REDACTED_*]` placeholders.

Useful flags:
- `--url wss://your-domain/ws/audio --api-key "$API_KEY"` — connect to an authenticated remote deployment
- `--language en` — fix transcription language (default `en`)
- `--rms-threshold 0.012 --pause-seconds 0.7` — tune voice-activity sensitivity and pause split

## Configuration

Copy `.env.example` to `.env` to override defaults (restart the app after editing):

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `base` | Whisper model (`tiny`, `base`, `small`, etc.) |
| `CPU_THREADS` | *(auto)* | Threads per worker (`2` on >=3 CPUs; set `4` for fastest local single-caller latency) |
| `POOL_WORKERS` | *(auto)* | Worker count (`(effective_cpus - 1) // CPU_THREADS`) |
| `API_KEY` | *(blank)* | Require `X-API-Key` or `Authorization: Bearer` on `/ws/audio` |
| `REDIS_URL` | `redis://localhost:6379/0` | Tier 2 cache (leave blank for Tier 1 in-memory only) |

## Monitoring (Prometheus & Grafana)

While `docker compose up -d` is running, start the local monitoring containers alongside it:

```bash
DOMAIN=localhost GRAFANA_ADMIN_PASSWORD=admin ENV_FILE=.env.example \
  docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --no-deps prometheus grafana
```

- **Grafana:** `http://127.0.0.1:3000` (login `admin` / `admin` → **Dashboards → EchoShield Overview**)
- **Prometheus:** `http://127.0.0.1:9090`
- **Raw metrics:** `http://127.0.0.1:8000/metrics`

## Tests & Benchmarks

```bash
make check      # ruff check + ruff format --check + pytest (36 tests)
make profile    # synthetic cold-vs-warm pipeline benchmark
```

See [RESULTS.md](RESULTS.md) for measured Apple M1 / ARM64 Docker latency, Redis cache, concurrency, and PII redaction benchmarks.

## HTTP & WebSocket Endpoints

- `GET /healthz` — liveness probe
- `GET /readyz` — readiness probe (checks live worker pool + Redis status)
- `GET /metrics` — Prometheus metrics (blocked publicly by Caddy in prod)
- `WS /ws/audio` — real-time transcription & redaction:
  - **Query params:** `?encoding=wav` (default) or `?encoding=pcm16&sample_rate=16000` (`8000`–`48000`), optional `&language=en` (2–3 letter ISO code; defaults to auto-detect).
  - **Auth:** When `API_KEY` is set, send `X-API-Key: <key>` or `Authorization: Bearer <key>` on the WebSocket handshake.
  - **Request:** Binary audio frames (WAV container or raw little-endian PCM16, up to `MAX_CHUNK_BYTES`, max `60s` per chunk).
  - **Response (JSON):**
    - Success: `{"type": "transcript", "seq": 1, "redacted_text": "...", "redaction_count": 1, "language": "en", "duration_ms": 142.3, "is_silent": false}`
    - Per-chunk error (socket stays open): `{"type": "error", "seq": 2, "code": "invalid_audio", "message": "could not decode audio chunk"}`

## Deploying for $0/month (OCI Always Free)

See [deploy/OCI_DEPLOY.md](deploy/OCI_DEPLOY.md) for the complete Oracle Cloud Always Free ARM64 setup, Caddy TLS, SSH-tunneled Grafana, and GitHub Actions auto-deploy guide.
