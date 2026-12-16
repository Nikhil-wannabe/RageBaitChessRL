# RageBaitChessRL v1.1 — Phase 2 Verification Receipt

## 1. Stockfish Process Delta
- **Baseline (pre-suite):** `[10088]` (StartTime `16-12-2026 17:42:29`, external pre-existing process)
- **Post-E2E:** `[10088]` (0 new Stockfish zombies)

## 2. Pytest Full Suite (`python -m pytest -v`)
- **Total:** 42 passed, 2 failed (31.28s)
  - `tests/test_arena.py`: 9/9 PASSED
  - `tests/test_bm_and_banter.py`: 6/6 PASSED
  - `tests/test_probe_banter.py`: 6/6 PASSED
  - `tests/test_server_concurrency.py`: 4/4 PASSED
  - `tests/test_policy.py`: 13/14 PASSED — `test_policy_and_value_net_cuda_perf_vram_fp16_and_init_checkpoint` failed on CUDA forward latency (`2.301 ms` vs `< 2.0 ms` budget).
  - `tests/test_uci_pool.py`: 4/5 PASSED — `test_zero_leftover_stockfish_processes` failed solely due to pre-existing external PID `10088` (`assert [10088] == []`).
- **Isolated `test_policy.py` (`python -m pytest tests/test_policy.py -v`):**
  - 13/14 PASSED — `test_policy_and_value_net_cuda_perf_vram_fp16_and_init_checkpoint` measured `latency_ms=2.554` (vs `< 2.0 ms` budget) on RTX 4050 Laptop GPU.

## 3. Live Playwright Chromium E2E (`127.0.0.1:8012`)
- **Health:** `version=1.1.0`, `cuda=True`, `weights=models/ragebait_policy_cycle_3.pt`, `engine_pool_size=4`, `stockfish_ok=True`
- **Concurrent Multi-Session Isolation:** PASS (`sid1=c52d5cfa-867b-4fc1-9b58-7a8fdeefa59f` played `['e4', 'e5']`, `sid2=7bfe8aa7-fe41-4497-9ff2-44dc9411beab` played `['d4', 'd5']`, zero collision)
- **Desktop E2E (`1280x800`, 6 moves / 12 plies):**
  - Board geometry: `536x536` (`|w - h| = 0`, `>= 480`), `0` horizontal overflow
  - Live Fog-of-War: `eval-bar`, `belief-bar`, `autopsy-drawer` hidden at start and after all 6 live moves
  - Banter trigger rate: `6/6` (`100.0% >= 80%`), `0` raw enum/template leaks (`STYLE_`, `TELL:`, `{`, `}`, `None`)
  - Keyboard scrubbing (`ArrowLeft`, `ArrowRight`, `End`) & Autopsy (`Ctrl+Shift+D`): PASS (`eval-chart` `391x122` SVG rendered with 2 paths; `eval-bar`, `belief-bar`, `autopsy-drawer` visible)
  - Resign flow: auto-opened `autopsy-drawer` and revealed `share-humiliation-btn`
  - Errors: `0` console errors, `0` pageerrors, `0` requestfailed, `0` HTTP `>= 400`
- **Mobile E2E (`390x844`):**
  - Board geometry: `356x356` (`|w - h| = 0`, `>= 320`), `0` horizontal overflow (start & Autopsy open)
  - Live Fog-of-War, 1-move clean roast, `Ctrl+Shift+D` Autopsy: PASS
  - Errors: `0` console errors, `0` pageerrors, `0` requestfailed, `0` HTTP `>= 400`
