# Hosting & Deployment Guide (RageBaitChessRL v1.1)

RageBaitChessRL runs as a single stateless-per-session FastAPI service (`server.py`) backed by a bounded Stockfish process pool (`STOCKFISH_POOL_SIZE=4`), shared read-only PyTorch weights (`models/ragebait_policy_cycle_3.pt`), and automatic idle session TTL eviction (`SESSION_TTL_SEC=1800`, `MAX_SESSIONS=64`).

---

## 1. Instant Free Public URL via Cloudflare Tunnel (Local Machine)

Run the server locally (uses your local GPU if CUDA is available, or CPU automatically) and expose it over HTTPS in one command—no port forwarding or account required:

```bash
# Terminal 1: start the FastAPI server
python server.py --host 127.0.0.1 --port 8000

# Terminal 2: open an instant public HTTPS tunnel
cloudflared tunnel --url http://localhost:8000
```

Cloudflare prints a `https://<random>.trycloudflare.com` URL you can share immediately.

---

## 2. Docker / `docker compose` on Any Cheap CPU VPS

The included `Dockerfile` uses `python:3.12-slim`, installs Stockfish from Debian `apt`, and installs CPU-only PyTorch (avoiding multi-GB CUDA wheels).

```bash
# Build and start in detached mode
docker compose up -d --build

# Verify health
curl -fsS http://localhost:8000/api/health
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `STOCKFISH_POOL_SIZE` | `4` | Number of persistent Stockfish worker processes |
| `MAX_SESSIONS` | `64` | Maximum concurrent active game sessions |
| `SESSION_TTL_SEC` | `1800` | Idle session eviction timeout in seconds (30 min) |
| `STOCKFISH_PATH` | Auto-detected | Path to Stockfish binary (`/usr/games/stockfish` in Docker) |
| `DEVICE` | Auto (`cuda`/`cpu`) | Force `cpu` or `cuda` |

---

## 3. Cloud PaaS Deploy (Railway & Fly.io)

Both platforms detect `Dockerfile` automatically.

### Railway
```bash
railway login
railway init
railway up
```
Set `PORT=8000` (or let Railway route to `EXPOSE 8000`) and optionally `STOCKFISH_POOL_SIZE=4`.

### Fly.io
```bash
fly launch --no-deploy
# Ensure internal_port = 8000 in fly.toml, then:
fly scale memory 2048
fly deploy
```
Recommend at least **2 vCPU / 2 GB RAM** so PyTorch weights + 4 Stockfish workers run comfortably.
