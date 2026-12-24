# Hugging Face Spaces Deployment Guide (Docker SDK)

This guide covers deploying **RageBaitChessRL** to [Hugging Face Spaces](https://huggingface.co/spaces) using the **Docker SDK** (`sdk: docker`, `app_port: 7860`) on the free **CPU basic (2 vCPU / 16 GB RAM)** hardware tier.

---

## 1. Architecture & HF Spaces Compliance

- **Port & Proxy**: `README.md` YAML frontmatter declares `sdk: docker` and `app_port: 7860`. `Dockerfile` listens on `0.0.0.0:${PORT:-7860}` with `--workers 1 --proxy-headers --forwarded-allow-ips='*' --limit-concurrency 128 --timeout-graceful-shutdown 6`.
- **Non-Root & Read-Only RootFS**: Container runs as `USER 1000` (`useradd -m -u 1000 user`) with `HOME=/tmp`, `XDG_CACHE_HOME=/tmp/.cache`, `TORCH_HOME=/tmp/.cache/torch`, `TMPDIR=/tmp`, and `PYTHONDONTWRITEBYTECODE=1`. Zero runtime writes occur under `/app`.
- **2-vCPU Resource Budget**: `STOCKFISH_POOL_WORKERS=2`, `TORCH_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and `OPENBLAS_NUM_THREADS=2` prevent thread oversubscription on 2-vCPU CFS-throttled containers.
- **CPU-Only Image & Zero Git LFS**: `Dockerfile` installs CPU-only PyTorch (`https://download.pytorch.org/whl/cpu`) and minimal pinned deps from `requirements-hf.txt`, plus Stockfish from Debian Bookworm (`apt-get`) verified at build time with a `uciok` smoke check. The staged runtime repo is ~2.3 MB total (`models/ragebait_policy_cycle_3.pt` is `1.49 MB`, well under HF's 10 MB non-LFS file limit).
- **Iframe & API Hardening**: `/docs`, `/redoc`, and `/openapi.json` are disabled by default (`ENABLE_API_DOCS=0`). Responses emit an HF-compatible `Content-Security-Policy` (`frame-ancestors 'self' https://huggingface.co https://*.hf.space`) without `X-Frame-Options`, and `/api/health` returns HTTP `200` only when Stockfish workers and model/corpus components are healthy (`503` if degraded).

---

## 2. Space Visibility: Protected vs. Public vs. Private

When creating the Space on Hugging Face:

| Visibility | Playable Public `.hf.space` URL? | Source Code & Roast Corpus Public? | Recommendation |
|---|---|---|---|
| **Protected** | Yes (`https://<owner>-<space>.hf.space`) | **No** (repo, git history, `data/*.json`, and weights stay private) | **Recommended** for sharing a public game link while keeping source code and roast corpora private |
| **Private** | No (owner/org members only) | **No** | Use for staging/QA validation before public release |
| **Public** | Yes | Yes (anyone can view/clone the repo) | Only if you intend to open-source everything |

> **Tip**: Start with a **Private** staging Space (e.g. `<your-user>/ragebait-chess-staging`) to verify the Docker build and `/api/health`, then deploy to a **Protected** production Space so players can play at `https://<your-user>-<space>.hf.space` without exposing `src/`, `data/humiliation_corpus.json`, or `data/transcript_corpus.json`.

---

## 3. Stage the Clean Runtime Bundle (`scripts/prep_hf_deploy.ps1`)

**Never push the full development repository directly to Hugging Face Spaces.** The working tree contains non-runtime dev artifacts (including Windows Stockfish `~98 MB`, unused `.pt` checkpoints, `tests/`, `artifacts/`, and logs) that exceed HF's 10 MB non-LFS limit or bloat builds.

Run the staging script from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/prep_hf_deploy.ps1
```

By default this creates a clean, allowlisted deployment folder at `dist/hf_space` containing only:
- `README.md`, `Dockerfile`, `.dockerignore`, `requirements-hf.txt`
- `server.py`, `src/*.py`, `web/**/*`
- `data/humiliation_corpus.json`, `data/transcript_corpus.json`
- `models/ragebait_policy_cycle_3.pt`

The script automatically enforces 4 pre-flight gates and exits non-zero if any fail:
1. **10 MB Non-LFS Cap**: Every staged file is strictly `< 10,485,760` bytes (zero Git LFS required).
2. **Weights Integrity**: `models/ragebait_policy_cycle_3.pt` matches SHA-256 `DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962`.
3. **HF Frontmatter Check**: `README.md` starts with valid YAML frontmatter declaring `sdk: docker` and `app_port: 7860`.
4. **Hygiene Gate**: Zero forbidden dev files (`bin/`, unused checkpoints, `tests/`, `artifacts/`, `scripts/`, `.env*`, `*.log`) or local machine user paths in staged files.

---

## 4. `HF_TOKEN` Secret Hygiene & Push Workflow

1. Create a **fine-grained** Hugging Face access token at `https://huggingface.co/settings/tokens` with **Write** permission scoped **only** to your target Space repository.
2. **NEVER** commit `HF_TOKEN`, `.env`, or credentials embedded in remote URLs (`https://user:hf_xxx@...`) to any git repo or `.git/config`.
3. Authenticate cleanly using `hf auth login` / `huggingface-cli login`, git credential manager, or an ephemeral shell environment variable:

```powershell
# Example: initialize clean git repo inside dist/hf_space and push via credential helper
cd dist/hf_space
git init -b main
git add .
git commit -m "Deploy RageBaitChessRL to HF Spaces"

# Set remote WITHOUT embedding any token in the URL
git remote add space https://huggingface.co/spaces/<your-user>/<your-space>

# Push (git credential helper prompts for your HF username + fine-grained HF_TOKEN)
git push --force space main
```

Alternatively, upload via the official Hugging Face CLI without touching git credentials:

```powershell
$env:HF_TOKEN = "<your-fine-grained-space-token>"
hf upload <your-user>/<your-space> dist/hf_space . --repo-type space --delete="*"
Remove-Item Env:HF_TOKEN
```

### Optional Space Settings -> Variables & Secrets

You can tune runtime behavior in **Space Settings -> Variables and secrets** without rebuilding:

| Variable | Default | Purpose |
|---|---|---|
| `STOCKFISH_POOL_WORKERS` | `2` | Persistent Stockfish worker processes (2 for 2-vCPU Spaces) |
| `TORCH_NUM_THREADS` | `2` | PyTorch CPU intra-op threads |
| `MAX_SESSIONS` | `64` | Global active session cap |
| `MAX_SESSIONS_PER_IP` | `8` | Per-IP active session cap |
| `RATE_LIMIT_NEW_GAME_PER_MIN` | `20` | Per-IP new-game rate limit |
| `RATE_LIMIT_MOVE_PER_MIN` | `90` | Per-IP move rate limit |
| `EXPECTED_WEIGHTS_SHA256` | *(unset)* | Optional startup SHA-256 verification for `cycle_3.pt` |
| `REQUIRE_SESSION_TOKEN` | `0` | Set to `1` to enforce `X-Session-Token` on every session API call |
| `ENABLE_API_DOCS` | `0` | Leave `0` in production to keep `/docs` and `/openapi.json` disabled |

---

## 5. Cold-Wake Behavior (48-Hour Idle Sleep)

On the Hugging Face free **CPU basic** tier, Spaces automatically enter sleep mode after **48 hours** of inactivity:

- **Wake Latency**: The first visitor after sleep triggers a container cold start (typically 10–30 seconds for container boot, PyTorch/model load, and Stockfish pool startup).
- **Readiness Probing**: `Dockerfile` configures `HEALTHCHECK --start-period=30s` against `http://127.0.0.1:7860/api/health`. HF Spaces routes traffic once the container responds on port `7860`.
- **Graceful Frontend Recovery**: `web/app.js` detects transient `502`/`503`/wake responses on `/api/new_game`, displays a `"Waking engine..."` status toast, and retries with bounded exponential backoff. If an existing game session expires (`404`) after idle timeout or container sleep, the client automatically starts a fresh session.
- **Ephemeral Memory**: Sessions live strictly in RAM (`SESSION_TTL_SEC=1800`) and reset cleanly on restart—no persistent storage volume is required.

---

## 6. Local HF-Parity Verification Before Pushing

Test the exact HF Spaces container configuration locally (read-only rootFS, `/tmp` tmpfs, 2 vCPU cap, UID `1000`, port `7860`):

```bash
docker compose up -d --build
```

Verify readiness:

```powershell
Invoke-RestMethod http://127.0.0.1:7860/api/health
```

Expected response: `status: "ok"`, `device: "cpu"`, `cuda: false`, `stockfish_ok: true`, and `model_sha256`.
