---
title: RageBaitChessRL
emoji: ♟️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# RageBaitChessRL

Hybrid Stockfish + Decoupled Actor-Critic RL chess agent that profiles opponent skill via Bayesian inference, sets high-temptation "Poisoned-Candy" traps within strict safety floors, adapts move cadence, and delivers context-matched psychological banter—while automatically locking into Serious mode against strong opponents or when defending/converting.

## Production Weights

- **Checkpoint**: `models/ragebait_policy_cycle_3.pt`
- **SHA-256**: `DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962`

## Verified Cycle 3 Metrics (`GAOKAO_REPORT.json`)

- **WAC-55 Tactical Gate**: `53/55` (`96.36%`, `gate_passed: true`)
- **Engine Ladder (80 games, 20/tier)**:
  - Skill 5: `20W / 0D / 0L` (`100.0%` win, `100.0%` non-loss, `0` thrown wins)
  - Skill 10: `18W / 2D / 0L` (`90.0%` win, `100.0%` non-loss, `0` thrown wins)
  - Skill 15: `16W / 3D / 1L` (`80.0%` win, `95.0%` non-loss, `1` thrown win)
  - Skill 20: `0W / 20D / 0L` (`100.0%` non-loss, `0` thrown wins)
- **Bayesian Move-10 Convergence (60 games)**: `88.33%` overall (`Beginner 80.0%`, `Intermediate 80.0%`, `Club 93.33%`, `Shark 100.0%`)
- **3-Way A/B Proof (48 games each)**:
  - `trained_policy`: `100.0%` win, `0.0%` thrown win, `93.75%` blunder induction, `11.4803` mean trap reward, `82.0134` mean total reward
  - `init_policy`: `100.0%` win, `85.42%` blunder induction, `10.3656` mean trap reward, `69.5389` mean total reward (`trained_vs_init` total reward diff `+12.4745`, `p = 0.030897`)
  - `stockfish_pv1`: `100.0%` win, `0.0%` blunder induction, `0.0` mean trap reward, `72.4589` mean total reward (`trained_vs_pv1` trap reward `p = 0.0001`, total reward `p = 0.037396`)

## Quickstart

### 1. Launch the Web Arena (Local)

```powershell
python server.py
```

Open `http://127.0.0.1:7860` (override with `PORT` env var or `--port 7860`).

### 2. Run with Docker / Docker Compose (HF Spaces Parity)

```bash
docker compose up -d --build
```

Open `http://127.0.0.1:7860` and check readiness at `http://127.0.0.1:7860/api/health`. The container runs as non-root UID `1000` with CPU-only PyTorch, Stockfish from Debian Bookworm, read-only root filesystem compatibility (`HOME=/tmp`), and 2-vCPU thread caps (`STOCKFISH_POOL_WORKERS=2`, `TORCH_NUM_THREADS=2`).

### 3. Deploy to Hugging Face Spaces (Docker SDK)

This repository is pre-configured for Hugging Face Spaces (`sdk: docker`, `app_port: 7860`). See [`HOSTING_HF.md`](HOSTING_HF.md) for the clean staging workflow, **Protected** Space visibility setup, `HF_TOKEN` secret hygiene, and cold-wake behavior, or [`HOSTING.md`](HOSTING.md) for VPS / Railway / Fly.io / Cloudflare Tunnel options.

### 4. Standard UCI Engine CLI

```powershell
python ragebait_uci.py
```

Supports `uci`, `isready`, `setoption name Mode value ragebait|serious|pv1`, `setoption name WeightsPath value ...`, `ucinewgame`, `position startpos|fen ... [moves ...]`, `go ...`, `stop`, and `quit`.
