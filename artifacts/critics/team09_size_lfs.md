# Team 09 Audit: Repo Size, HF 10 MB Non-LFS Limits & Docker Context Bloat

**Scope**: `c:\Users\nkris\Downloads\RageBaitChessRL` | **HF Non-LFS Hard Limit**: `10,485,760 B` (`10.000 MB`)

## Summary Totals

| Metric | Count | Exact Bytes | MB | Notes |
| --- | ---: | ---: | ---: | --- |
| Tracked files (`git ls-files`) | 185 | 9,962,400 | 9.501 | 0 files > 10 MB |
| Untracked files (excl `.git`) | 43 | 104,031,732 | 99.212 | `bin/stockfish.exe` = 98.273 MB |
| Working tree (excl `.git`) | 228 | 113,994,132 | 108.713 | `bin/stockfish.exe` = 90.4% |
| `.git/` object store | - | 8,457,041 | 8.065 | 0 historical blobs > 10 MB (max `1,564,353 B`) |
| Total repo on disk (incl `.git`) | - | 122,451,173 | 116.779 | - |
| Minimal runtime deploy set | 44 | 2,375,414 | 2.265 | Excl `__pycache__` & missing `requirements-hf.txt` |
| `models/ragebait_policy_cycle_3.pt` | 1 | 1,563,945 | 1.491 | **VERIFIED < 10 MB** (14.9% of limit) |

## Top 25 Largest Files (Tracked & Untracked, excl `.git`)

| # | Path | Bytes | MB | Tracked | >10 MB |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | `bin/stockfish.exe` | 103,046,300 | 98.273 | False | **True** |
| 2 | `models/ragebait_policy_cycle_0_smoke.pt` | 1,564,353 | 1.492 | True | False |
| 3 | `models/ragebait_policy_cycle_3.pt` | 1,563,945 | 1.491 | True | False |
| 4 | `models/ragebait_policy_cycle_2.pt` | 1,563,881 | 1.491 | True | False |
| 5 | `models/ragebait_policy_cycle_1.pt` | 1,563,881 | 1.491 | True | False |
| 6 | `models/init.pt` | 1,557,661 | 1.486 | True | False |
| 7 | `data/elo_tilt_stats.json` | 247,922 | 0.236 | True | False |
| 8 | `artifacts/final-gui-v11.png` | 167,882 | 0.160 | True | False |
| 9 | `artifacts/critic_ui_desktop.png` | 159,179 | 0.152 | True | False |
| 10 | `data/transcript_corpus.json` | 157,119 | 0.150 | True | False |
| 11 | `tests/__pycache__/test_policy.cpython-312-pytest-9.1.1.pyc` | 123,655 | 0.118 | False | False |
| 12 | `data/humiliation_corpus.json` | 98,747 | 0.094 | True | False |
| 13 | `artifacts/final-gui.png` | 87,947 | 0.084 | True | False |
| 14 | `src/ragebait_agent.py` | 76,304 | 0.073 | True | False |
| 15 | `tests/__pycache__/test_bm_and_banter.cpython-312-pytest-9.1.1.pyc` | 75,500 | 0.072 | False | False |
| 16 | `src/__pycache__/ragebait_agent.cpython-312.pyc` | 72,927 | 0.070 | False | False |
| 17 | `artifacts/critic_ui_mobile.png` | 72,874 | 0.069 | True | False |
| 18 | `web/vendor/chess.js` | 69,831 | 0.067 | True | False |
| 19 | `tests/__pycache__/test_uci_pool.cpython-312-pytest-9.1.1.pyc` | 59,104 | 0.056 | False | False |
| 20 | `web/app.js` | 53,958 | 0.051 | True | False |
| 21 | `tests/__pycache__/test_server_concurrency.cpython-312-pytest-9.1.1.pyc` | 48,739 | 0.046 | False | False |
| 22 | `research/RL_PSYCH_MATH.md` | 48,372 | 0.046 | True | False |
| 23 | `__pycache__/server.cpython-312.pyc` | 45,903 | 0.044 | False | False |
| 24 | `tests/__pycache__/test_arena.cpython-312-pytest-9.1.1.pyc` | 44,357 | 0.042 | False | False |
| 25 | `scripts/mine_transcripts.py` | 44,355 | 0.042 | True | False |

## Minimal Runtime Deploy Set

| Path | Files | Bytes | MB | Status |
| --- | ---: | ---: | ---: | --- |
| `server.py` | 1 | 29,720 | 0.028 | Present |
| `src/` (excl `__pycache__`) | 14 | 281,335 | 0.268 | Present |
| `web/` | 24 | 240,923 | 0.230 | Present |
| `data/humiliation_corpus.json` | 1 | 98,747 | 0.094 | Present |
| `data/transcript_corpus.json` | 1 | 157,119 | 0.150 | Present |
| `models/ragebait_policy_cycle_3.pt` | 1 | 1,563,945 | 1.491 | Present (<10 MB) |
| `Dockerfile` | 1 | 1,251 | 0.001 | Present |
| `.dockerignore` | 1 | 132 | 0.000 | Present |
| `requirements-hf.txt` | 0 | 0 | 0.000 | **MISSING** |
| `README.md` | 1 | 2,242 | 0.002 | Present |
| **Total** | **45** | **2,375,414** | **2.265** | - |

## Directory & Bloat Breakdown (excl `.git`)

- `bin/`: 1 file, `103,046,300 B` (`98.273 MB`) — `bin/stockfish.exe` (untracked)
- `models/`: 5 files, `7,813,721 B` (`7.452 MB`) — 4 unused tracked checkpoints (`6,249,776 B`) + `cycle_3.pt` (`1,563,945 B`)
- `artifacts/`: 121 files, `912,253 B` (`0.870 MB`)
- `*.pyc` (all `__pycache__/`): 23 files, `819,323 B` (`0.781 MB`, untracked)
- `tests/` (incl `__pycache__`): 13 files, `509,968 B` (`0.486 MB`)
- `data/`: 3 files, `503,788 B` (`0.480 MB`) — includes `elo_tilt_stats.json` (`247,922 B`)
- `scripts/`: 8 files, `139,527 B` (`0.133 MB`) — includes `scripts/nudge-swarm.log` (`1,415 B`, untracked)
- `research/`: 5 files, `90,715 B` (`0.087 MB`)
- `.pytest_cache/`: 5 files, `4,101 B` (`0.004 MB`, untracked)

## Tickets

- `C09S-01` | `P1` | `bin/stockfish.exe:1` | `bin/stockfish.exe` is `103,046,300 B` (`98.273 MB`, 90.4% of working tree), exceeding HF's `10,485,760 B` non-LFS hard limit by 9.83x; currently safe only via `.gitignore:6` and `.dockerignore:6`, but any unignored copy/staging breaks `git push` to HF. | Keep `bin/stockfish.exe` untracked and excluded; for clean HF deploy staging, copy only the `2.265 MB` minimal runtime set (Docker installs Linux `stockfish` via `apt-get` at `Dockerfile:13`).
- `C09S-02` | `P1` | `requirements.txt:4-6` | `requirements.txt` specifies `--extra-index-url https://download.pytorch.org/whl/cu126`, `torch==2.14.1+cu126`, and `pytest>=9.0.0`, pulling multi-GB CUDA wheels on CPU hosts; `requirements-hf.txt` is missing (`0 B`), forcing `Dockerfile:20-28` to inline pip packages. | Add `requirements-hf.txt` with `--extra-index-url https://download.pytorch.org/whl/cpu` and `torch==2.14.1` + runtime deps (`python-chess>=1.11.2`, `numpy>=2.0.0`, `fastapi>=0.168.0`, `uvicorn>=0.57.0`, `httpx>=0.28.0`), and use `COPY requirements-hf.txt` + `pip install --no-cache-dir -r requirements-hf.txt` in `Dockerfile`.
- `C09S-03` | `P1` | `models/:1` | 4 unused tracked checkpoints (`init.pt` `1,557,661 B`, `ragebait_policy_cycle_0_smoke.pt` `1,564,353 B`, `ragebait_policy_cycle_1.pt` `1,563,881 B`, `ragebait_policy_cycle_2.pt` `1,563,881 B`) consume `6,249,776 B` (`5.960 MB`, 62.7% of tracked repo) while runtime uses only `ragebait_policy_cycle_3.pt` (`1,563,945 B`). | Stage a clean HF deploy repo containing only `models/ragebait_policy_cycle_3.pt` (already enforced for Docker via `.dockerignore:11-12`), or `git rm` unused checkpoints from the deploy branch.
- `C09S-04` | `P1` | `.gitattributes:1` | `.gitattributes` is missing; zero Git LFS rules exist for `*.pt`, `*.exe`, or `*.png`. `git rev-list --objects --all` shows 0 blobs > 10 MB today (largest: `1,564,353 B`), so direct `git push` works now, but any future >10 MB commit permanently blocks HF `git push`. | Create `.gitattributes` with `*.pt filter=lfs diff=lfs merge=lfs -text`, `*.exe filter=lfs diff=lfs merge=lfs -text`, `*.png filter=lfs diff=lfs merge=lfs -text` (or push a clean orphan deploy branch without LFS if keeping `<10 MB` per file).
- `C09S-05` | `P2` | `.dockerignore:1-12` | `.dockerignore` uses unanchored `__pycache__/` and `.pytest_cache/` (missing nested `src/__pycache__/`), omits `.venv/`, `venv/`, `node_modules/`, `*.log`, `*.tmp`, `README.md`, `requirements.txt`, `ragebait_uci.py`, `.gitignore`, and `Dockerfile:34` (`COPY data/*.json ./data/`) copies `data/elo_tilt_stats.json` (`247,922 B`) unused by `server.py`. | Update `.dockerignore` to use `**/__pycache__/`, `**/.pytest_cache/`, `.venv/`, `venv/`, `node_modules/`, `*.log`, `*.tmp`, `README.md`, `requirements.txt`, `ragebait_uci.py`, `.gitignore`, and explicitly copy only `humiliation_corpus.json` and `transcript_corpus.json` in `Dockerfile:34` (or add `data/elo_tilt_stats.json` to `.dockerignore`).
- `C09S-06` | `P2` | `.gitignore:1-9` | `.gitignore` omits `*.log` (`scripts/nudge-swarm.log`, `1,415 B` untracked), `*.pyo`, and `.env`; tracked non-runtime dirs (`artifacts/` `912,253 B`, `tests/` `509,968 B`, `scripts/` `139,527 B`, `research/` `90,715 B`) add `1,652,463 B` (`1.576 MB`) to git push. | Add `*.log`, `*.pyo`, and `.env` to `.gitignore`; exclude `artifacts/`, `tests/`, `scripts/`, `research/` when staging the HF Spaces deploy repo.
