# Deploying EchoShield for $0/month on Oracle Cloud Always Free

This guide deploys EchoShield with automatic Let's Encrypt TLS (`wss://`), private RAM-only Redis, and localhost-only Prometheus + Grafana on a single Oracle Cloud Infrastructure (OCI) Always Free ARM64 VM.

---

## 1. Create the Always Free ARM64 Instance ($0)

### 1a. Generate an SSH key on your local machine

```bash
ssh-keygen -t ed25519 -f ~/.ssh/oci_echoshield -C "echoshield-oci"
cat ~/.ssh/oci_echoshield.pub
```

Copy the printed `ssh-ed25519 ...` line — you will paste it into OCI in Step 1b.

### 1b. Create the VM in the OCI Console

Sign in at `https://cloud.oracle.com` and make sure the top-right region selector is set to your **Home Region** (Always Free `VM.Standard.A1.Flex` is free only in your Home Region).

1. Open the top-left menu (`☰`) → **Compute** → **Instances** → click **Create instance**.
2. **Name:** `echoshield` (keep the default compartment).
3. **Placement:** Keep the default Availability Domain (`AD-1`).
4. **Image and shape** → click **Edit**:
   - **Image** → click **Change image** → select **Canonical Ubuntu** → **Canonical Ubuntu 24.04** (or `22.04`) → **Select image**. *(Do not pick Oracle Linux; `bootstrap-oci.sh` targets Ubuntu.)*
   - **Shape** → click **Change shape** → select **Ampere** → check **`VM.Standard.A1.Flex`** and verify it shows the **Always Free-eligible** badge.
   - Set **Number of OCPUs** to `4` and **Amount of memory (GB)** to `24` (Always Free covers up to 4 OCPUs + 24 GB RAM total across your tenancy) → **Select shape**.
5. **Networking (Primary VNIC)** → click **Edit**:
   - Choose **Create new virtual cloud network** and **Create new public subnet** (or select an existing public subnet).
   - Ensure **Assign a public IPv4 address** is selected.
6. **Add SSH keys:**
   - Choose **Paste public keys** and paste your `oci_echoshield.pub` line from Step 1a.
7. **Boot volume:** Leave the default (`47 GB` — Always Free includes up to `200 GB` total block storage).
8. Click **Create**. Wait ~1 minute until the status turns **Running**, then copy the **Public IP address** under **Instance access**.

> **If you see *"Out of capacity for shape VM.Standard.A1.Flex"*:**
> 1. Click **Edit** on **Placement** and try another Availability Domain (`AD-2` or `AD-3`, if available in your region).
> 2. Or lower the shape to **`2 OCPUs` / `12 GB RAM`** (still plenty for EchoShield) and retry — ARM free capacity fluctuates by region/hour.

### 1c. Set a $1 Billing Alert (Safety Guardrail)

1. Open `☰` → **Billing & Cost Management** → **Budgets** → **Create Budget**.
2. Target your root compartment, set **Monthly Budget Amount** to `1` ($1), add an alert at `100%` of actual spend, and enter your email.

---

## 2. Open Only Ports 22, 80, and 443 in OCI VCN

1. On your `echoshield` instance page, under **Primary VNIC**, click your **Subnet** name.
2. Under **Security Lists**, click **Default Security List for ...**.
3. Click **Add Ingress Rules** and add these rules (port `22` is usually already present):

| Source CIDR | IP Protocol | Destination Port Range | Description |
|-------------|-------------|------------------------|-------------|
| `0.0.0.0/0` (or your IP) | TCP | `22` | SSH |
| `0.0.0.0/0` | TCP | `80` | Caddy Let's Encrypt HTTP-01 challenge + HTTPS redirect |
| `0.0.0.0/0` | TCP | `443` | Caddy HTTPS / WSS |
| `0.0.0.0/0` | UDP | `443` | Caddy HTTP/3 (optional) |

Do **not** open `8000`, `6379`, `9090`, or `3000`.

---

## 3. Point a Free Domain to the VM Public IP

Pick either $0 option:

- **DuckDNS (recommended):** Create a free subdomain at `https://www.duckdns.org` (e.g. `echoshield.duckdns.org`) and set its IP to your VM's public IPv4.
- **sslip.io (zero signup):** Use `<ip-with-dashes>.sslip.io` (e.g. `129-146-10-20.sslip.io`).

Verify DNS resolves to your VM IP before starting Caddy:

```bash
dig +short echoshield.duckdns.org
```

---

## 4. Bootstrap the VM and Launch

SSH into the VM and run the bootstrap script:

```bash
ssh -i ~/.ssh/oci_echoshield ubuntu@<OCI_PUBLIC_IP>
git clone https://github.com/<your-user>/EchoShield.git ~/EchoShield
cd ~/EchoShield
sudo bash deploy/bootstrap-oci.sh echoshield.duckdns.org
```

Before closing your current terminal, open a second terminal and verify SSH login still works (`ssh -i ~/.ssh/oci_echoshield ubuntu@<OCI_PUBLIC_IP>`). Logging back in also activates the `docker` group.

Then start the production stack:

```bash
cd ~/EchoShield
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
```

First startup downloads the `faster-whisper` `base` model (~145 MB) once into the `whisper-model-cache` Docker volume; all subsequent restarts and rebuilds load directly from disk offline.

---

## 5. Smoke-Test Production

```bash
# Public liveness & readiness
curl -fsS https://echoshield.duckdns.org/healthz
curl -fsS https://echoshield.duckdns.org/readyz

# Verify internal routes are blocked publicly (both must return 403)
curl -s -o /dev/null -w "%{http_code}\n" https://echoshield.duckdns.org/metrics
curl -s -o /dev/null -w "%{http_code}\n" https://echoshield.duckdns.org/docs
```

Read your generated `API_KEY` from `~/EchoShield/.env` on the VM (`grep '^API_KEY=' ~/EchoShield/.env`) and test a live `wss://` chunk from your local repo:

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
ssh -i ~/.ssh/oci_echoshield -N -L 3000:127.0.0.1:3000 ubuntu@<OCI_PUBLIC_IP>
```

Open `http://localhost:3000` in your browser using `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` from `~/EchoShield/.env`. The **EchoShield Overview** dashboard is pre-provisioned automatically.

---

## 7. Enable Automated CI/CD Deploys (Optional)

In GitHub → **Repository Settings → Secrets and variables → Actions**, add:

| Secret | Value |
|--------|-------|
| `OCI_HOST` | OCI VM public IPv4 (or domain) |
| `OCI_USER` | `ubuntu` |
| `OCI_SSH_KEY` | Contents of `~/.ssh/oci_echoshield` (or a dedicated deploy key whose `.pub` is in `~/.ssh/authorized_keys` on the VM) |
| `OCI_APP_DIR` | Optional (defaults to `$HOME/EchoShield`) |

Once set, every passing `CI` run on a `push` to `main` automatically pulls and rebuilds the stack on OCI and verifies `/healthz`.
