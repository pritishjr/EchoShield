# Deploying EchoShield for $0/month on Oracle Cloud Always Free

This guide deploys EchoShield with automatic Let's Encrypt TLS (`wss://`), private RAM-only Redis, and localhost-only Prometheus + Grafana on a single Oracle Cloud Infrastructure (OCI) Always Free ARM64 VM.

---

## 1. Stay Strictly Inside Always Free Limits ($0)

When creating the instance in the OCI Console, confirm every item shows the **Always Free-eligible** badge:

- **Shape:** `VM.Standard.A1.Flex` (Ampere ARM64) — up to **4 OCPUs** and **24 GB RAM** total across your tenancy.
- **Image:** Ubuntu 22.04 or 24.04 Minimal/Standard (`aarch64`).
- **Boot Volume:** Keep at default `47 GB` (Always Free allows up to `200 GB` total block storage).
- **Network:** Assign a public IPv4 address. Outbound egress includes `10 TB/month` free.
- **Safety guardrail:** In OCI Billing → **Budgets**, create a `$1` monthly budget alert so you are notified immediately if anything outside Always Free is ever created.

---

## 2. Open Only Ports 22, 80, and 443 in OCI VCN

In OCI Console → **Networking → Virtual Cloud Networks → <your VCN> → Security Lists → Default Security List → Ingress Rules**, ensure ONLY these rules exist:

| Source CIDR | Protocol | Destination Port | Purpose |
|-------------|----------|------------------|---------|
| `0.0.0.0/0` (or your IP) | TCP | `22` | SSH |
| `0.0.0.0/0` | TCP | `80` | Caddy Let's Encrypt HTTP-01 challenge + HTTPS redirect |
| `0.0.0.0/0` | TCP | `443` | Caddy HTTPS / WSS |
| `0.0.0.0/0` | UDP | `443` | Caddy HTTP/3 (optional) |

Do **not** open `8000`, `6379`, `9090`, or `3000`.

---

## 3. Point a Free Domain to the VM Public IP

Pick either $0 option:

- **DuckDNS (recommended):** Create a free subdomain at `https://www.duckdns.org` (e.g. `echoshield.duckdns.org`) and point it to your OCI VM's public IPv4.
- **sslip.io (zero signup):** Use `<ip-with-dashes>.sslip.io` (e.g. `129-146-10-20.sslip.io`).

Verify DNS resolves before starting Caddy:

```bash
dig +short echoshield.duckdns.org
```

---

## 4. Bootstrap the VM and Launch

SSH into your VM and clone the repo:

```bash
ssh ubuntu@<OCI_PUBLIC_IP>
git clone https://github.com/<your-user>/EchoShield.git ~/EchoShield
cd ~/EchoShield
sudo bash deploy/bootstrap-oci.sh echoshield.duckdns.org
```

Log out and back in so the `docker` group takes effect, then launch:

```bash
cd ~/EchoShield
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
```

First startup downloads the `faster-whisper` `tiny` model (~75 MB) into the `whisper-model-cache` Docker volume; subsequent rebuilds reuse it immediately.

---

## 5. Smoke-Test Production

```bash
# Public liveness & readiness
curl -fsS https://echoshield.duckdns.org/healthz
curl -fsS https://echoshield.duckdns.org/readyz

# Verify internal routes are blocked publicly (must return 403)
curl -s -o /dev/null -w "%{http_code}\n" https://echoshield.duckdns.org/metrics
curl -s -o /dev/null -w "%{http_code}\n" https://echoshield.duckdns.org/docs
```

Read your generated `API_KEY` from `~/EchoShield/.env` on the VM and test a live `wss://` chunk from your laptop:

```bash
uv run python - <<'EOF'
import asyncio, io, json, numpy as np, soundfile, websockets

buf = io.BytesIO()
soundfile.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")

async def test():
    async with websockets.connect(
        "wss://echoshield.duckdns.org/ws/audio?encoding=wav&language=en",
        additional_headers={"X-API-Key": "<YOUR_API_KEY>"},
    ) as ws:
        await ws.send(buf.getvalue())
        print(json.loads(await ws.recv()))

asyncio.run(test())
EOF
```

Expected response: `{"type": "transcript", "seq": 1, "redacted_text": "", "redaction_count": 0, "language": null, "duration_ms": ..., "is_silent": true}`.

---

## 6. View Grafana Safely (SSH Tunnel Only)

Prometheus (`127.0.0.1:9090`) and Grafana (`127.0.0.1:3000`) are never exposed publicly. Open a local tunnel whenever you want to inspect metrics:

```bash
ssh -N -L 3000:127.0.0.1:3000 ubuntu@<OCI_PUBLIC_IP>
```

Then open `http://localhost:3000` in your browser using `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` from `~/EchoShield/.env`. The **EchoShield Overview** dashboard is pre-provisioned automatically.

---

## 7. Enable Automated CI/CD Deploys (Optional)

In GitHub → **Repository Settings → Secrets and variables → Actions**, add:

| Secret | Value |
|--------|-------|
| `OCI_HOST` | OCI VM public IPv4 (or domain) |
| `OCI_USER` | `ubuntu` |
| `OCI_SSH_KEY` | Dedicated private SSH key whose public key is in `~/.ssh/authorized_keys` on the VM |
| `OCI_APP_DIR` | Optional (defaults to `$HOME/EchoShield`) |

Once set, every passing `CI` run on a `push` to `main` automatically pulls and rebuilds the stack on OCI and verifies `/healthz`.
