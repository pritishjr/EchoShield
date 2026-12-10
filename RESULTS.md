# EchoShield Benchmark Results

Measured locally on **Apple M1** (macOS ARM64 + Docker Desktop ARM64) at commit `15e6c8a`.
Model configuration across all Whisper runs: `faster-whisper` `base`, `DEVICE=cpu`, `COMPUTE_TYPE=int8`, `BEAM_SIZE=2`, `language=en`.

---

## 1. End-to-End Real-Speech WebSocket + Redis (ARM64 Docker)

**Setup:** `docker compose up -d --build` (`app` + `redis:7-alpine`) over `ws://127.0.0.1:8000/ws/audio?encoding=wav&language=en` using 12 spoken English WAV clips generated via macOS `say` + `afconvert` (16 kHz mono PCM16, 4.0–9.1 s each, 129–292 KB). Latencies are full client-side WebSocket round-trip times (frame upload + server processing + JSON reply).

| Pass | Worker Config | `n` | `mean` | `p50` | `p95` | Wall | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold Whisper (sequential) | `1 worker × 4 threads` | 6 | 1064.13 ms | **1046.94 ms** | **1241.79 ms** | 6.47 s | 0.9 /s |
| Warm Tier 1 LRU (WebSocket E2E) | `1 worker × 4 threads` | 30 | 12.65 ms | **12.87 ms** | **19.10 ms** | 0.39 s | 77.4 /s |
| Warm Tier 2 Redis (after `app` restart) | `1 worker × 4 threads` | 6 | 12.91 ms | **12.48 ms** | **18.85 ms** | 0.12 s | 48.3 /s |
| Warm Tier 2 Redis (after `app` restart) | `3 workers × 2 threads` | 6 | 10.74 ms | **10.82 ms** | **15.23 ms** | 0.10 s | 61.4 /s |
| 6x Concurrent Streams (uncached) | `1 worker × 4 threads` | 6 | 3461.64 ms | 3473.63 ms | 5857.90 ms | 5.90 s | 1.0 /s |
| 6x Concurrent Streams (uncached) | `3 workers × 2 threads` | 6 | 2811.58 ms | **2806.06 ms** | **3774.47 ms** | **3.81 s** | **1.6 /s** |

### Zero-PII & Redaction Verification
- **Redis audit (`redis-cli GET` across all 12 keys):** Every cached entry contained only `{"redacted_text", "redaction_count", "language", "is_silent"}` keyed with the active redaction ruleset hash (`:wav:hdr:en:base:int8:1efaff59`). Zero `raw_text` stored.
- **Confirmed live redactions:** Spoken emails (`"My email is [REDACTED_EMAIL]"`), formatted phones (`"my phone number is [REDACTED_PHONE]"`), and contextual bare 10-digit phones (`"My backup phone number is [REDACTED_PHONE]"` from `0123456789`).
- **Known ASR/regex limit observed:** When Whisper mis-transcribes spoken digits or domains (e.g., `1-2-3-45-6789`, `212-555-01999`, `bobatmail.com`), deterministic regexes miss those spans — upgrading to a larger Whisper model or NER post-pass addresses this.

---

## 2. `CPU_THREADS` Scaling (Native Apple M1, `scripts/profile_pipeline.py --mode real`)

**Setup:** In-process `pipeline.process_chunk()` benchmark (`unique=5, total=20`, 0.5 s 16 kHz WAV, `POOL_WORKERS=1`, Tier 1 `LocalCache` only).

| `CPU_THREADS` | Cold `p50` | Cold `mean` | Warm Tier 1 `p50` | Warm Tier 1 `p95` |
|---:|---:|---:|---:|---:|
| `1` | 647.88 ms | 1192.33 ms | 0.01 ms | 0.18 ms |
| `2` *(default on >=3 CPUs)* | 522.90 ms | 1109.13 ms | 0.01 ms | 0.17 ms |
| `4` | **392.62 ms** | 1086.80 ms | 0.01 ms | 0.08 ms |

*Note: `profile_pipeline.py` generates pure sine tones; Whisper occasionally loops decoder tokens on non-speech audio (skewing sine-tone `p95` to ~2.1 s), so use Section 1 for real-speech tail latency.*

---

## 3. PII Redaction Microbenchmark (`app/redaction/patterns.py`)

**Setup:** `redact_text()` called 5,000 times sequentially on Apple M1 (Python 3.12).

| Input | `n` | `mean` | `p50` | `p95` |
|---|---:|---:|---:|---:|
| Multi-PII sentence (all 5 PII types) | 5,000 | 32.5 µs | **32.3 µs** | **36.5 µs** |
| Clean 20-word transcript (0 matches) | 5,000 | 37.7 µs | **24.4 µs** | **82.2 µs** |

---

## Reproducing Locally

```bash
# 1. Pipeline CPU_THREADS & Tier 1 cache benchmark (requires cached/downloadable Whisper model)
CPU_THREADS=1 POOL_WORKERS=1 uv run python scripts/profile_pipeline.py --mode real --chunks 20 --unique 5
CPU_THREADS=2 POOL_WORKERS=1 uv run python scripts/profile_pipeline.py --mode real --chunks 20 --unique 5
CPU_THREADS=4 POOL_WORKERS=1 uv run python scripts/profile_pipeline.py --mode real --chunks 20 --unique 5

# 2. PII redaction latency (microseconds)
uv run python -c "import statistics, time; from app.redaction.patterns import redact_text; s = 'Hi my email is Pritishatgmail.com, SSN 123-45-6789, card 4532 0151 1283 0366, phone number is 0123456789, key sk-proj1234567890abcdef'; t = sorted((lambda t0: (redact_text(s), (time.perf_counter()-t0)*1e6)[1])(time.perf_counter()) for _ in range(5000)); print(f'mean={statistics.fmean(t):.1f}us p50={statistics.median(t):.1f}us p95={t[int(len(t)*0.95)]:.1f}us')"
```
