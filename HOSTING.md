# Hosting & Deployment Guide (RageBaitChessRL v1.1)

RageBaitChessRL runs as a single stateless-per-session FastAPI service (`server.py`) backed by a bounded Stockfish process pool (`STOCKFISH_POOL_WORKERS=2`), shared read-only PyTorch weights (`models/ragebait_policy_cycle_3.pt`), and automatic idle session TTL eviction (`SESSION_TTL_SEC=1800`, `MAX_SESSIONS=64`).

---

## 1. Hugging Face Spaces (Docker SDK — Recommended Free Hosting)

This repository is pre-configured for **Hugging Face Spaces** (`sdk: docker`, `app_port: 7860`, non-root UID `1000`, CPU-only PyTorch, 2-vCPU thread caps, and zero Git LFS).

See the dedicated step-by-step guide in **[`HOSTING_HF.md`](HOSTING_HF.md)** for:
- Clean runtime bundle staging via `scripts/prep_hf_deploy.ps1`
- **Protected** Space visibility (public playable `.hf.space` URL while keeping source code and roast corpora private)
- `HF_TOKEN` secret hygiene
- 48-hour idle sleep and cold-wake behavior

---

## 2. Instant Free Public URL via Cloudflare Tunnel (Local Machine)

Run the server locally (uses your local GPU if CUDA is available, or CPU automatically) and expose it over HTTPS in one command—no port forwarding or account required:

```bash
# Terminal 1: start the FastAPI server
python server.py --host 127.0.0.1 --port 7860

# Terminal 2: open an instant public HTTPS tunnel
cloudflared tunnel --url http://localhost:7860
```

Cloudflare prints a `https://<random>.trycloudflare.com` URL you can share immediately.

---

## 3. Docker / `docker compose` on Any Cheap CPU VPS

The included `Dockerfile` uses `python:3.12-slim-bookworm`, installs Stockfish from Debian `apt` (with a build-time `uciok` smoke check), installs CPU-only PyTorch + `requirements-hf.txt`, and runs as non-root UID `1000` with `read_only: true` and `tmpfs: [/tmp]` parity in `docker-compose.yml`.

```bash
# Build and start in detached mode
docker compose up -d --build

# Verify health
curl -fsS http://127.0.0.1:7860/api/health
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PORT` | `7860` | HTTP listen port (`README.md` `app_port: 7860`, `Dockerfile`, `docker-compose.yml`) |
| `HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Bind address |
| `STOCKFISH_POOL_WORKERS` | `2` | Number of persistent Stockfish worker processes (fallback: `STOCKFISH_POOL_SIZE`) |
| `TORCH_NUM_THREADS` | `2` | PyTorch CPU intra-op thread cap (`OMP`/`MKL`/`OPENBLAS` also set to `2` in Docker) |
| `MAX_SESSIONS` | `64` | Maximum concurrent active game sessions |
| `MAX_SESSIONS_PER_IP` | `8` | Maximum concurrent active sessions per client IP |
| `SESSION_TTL_SEC` | `1800` | Idle session eviction timeout in seconds (30 min) |
| `STOCKFISH_PATH` | Auto-detected | Path to Stockfish binary (`/usr/games/stockfish` in Docker) |
| `DEVICE` | Auto (`cuda`/`cpu`) | Force `cpu` or `cuda` |

---

## 4. Cloud PaaS Deploy (Railway & Fly.io)

Both platforms detect `Dockerfile` automatically.

### Railway
```bash
railway login
railway init
railway up
```
Set `PORT=7860` (or let Railway route to `EXPOSE 7860`) and `STOCKFISH_POOL_WORKERS=2`.

### Fly.io
```bash
fly launch --no-deploy
# Ensure internal_port = 7860 in fly.toml, then:
fly scale memory 2048
fly deploy
```
Recommend at least **2 vCPU / 2 GB RAM** so PyTorch weights + 2 Stockfish workers run comfortably.
