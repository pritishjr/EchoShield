---
title: EchoShield Live Demo
emoji: 🛡️
colorFrom: slate
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# EchoShield Static Frontend (Hugging Face Static Space)

Browser client for [EchoShield](https://github.com/pritishjr/EchoShield) — connects over `wss://` to an EchoShield backend running on your Mac (via Cloudflare Quick Tunnel) or any hosted instance.

## Quick Local + Tunnel Setup (Mac)

1. Start EchoShield locally without auth (for browser WebSocket demo):
   ```bash
   REDIS_URL="" API_KEY="" make run
   ```
2. Expose port `8000` temporarily with a free Cloudflare Quick Tunnel:
   ```bash
   brew install cloudflared
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
3. Copy the printed `https://....trycloudflare.com` URL and paste it into this Space's **Backend URL** field, click **Connect**, and record or upload audio.
