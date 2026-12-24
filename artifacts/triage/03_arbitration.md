# RageBaitChessRL — Triage Council Binding Arbitration (`03_arbitration.md`)

- **Author**: `@triage-tradeoff-arbiter` (Triage Council)
- **Inputs**: `artifacts/triage/01_dedup_inventory.md`, `artifacts/triage/02_repro_receipts.md`, full existing `tests/test_*.py` assertions, critic reports (`team01`–`team10`), and direct read-only source audits (`server.py`, `src/config.py`, `web/app.js`).
- **Binding Tally (All 99 Deduplicated Tickets `T-001`..`T-099`)**:
  - **Binding `P0`**: **27** (all 27 scheduled across Team HF-1 / Team HF-2)
  - **Binding `P1`**: **51** (all 51 scheduled across Team HF-1 / Team HF-2)
  - **Binding `P2-Deferred`**: **20** (cleanly deferred post-HF; trivial `<5`-line opportunistic cleanups annotated)
  - **Binding `Rejected/FalsePos`**: **1** (`T-015` — intentional Section 5.3 monotone safety floor verified by 2 existing pytest assertions)
  - **Total Scheduled (`P0 + P1`)**: **78** | **Total Accounted**: **99 / 99** (`0` orphaned, `0` duplicated, `0` overlapping files across parallel workpacks)

---

## 1. Non-Negotiable Global Guardrails

1. **Zero Tensor-Shape Change (`models/ragebait_policy_cycle_3.pt`)**:
   - `models/ragebait_policy_cycle_3.pt` (`297,857` actor params, `87,010` critic params, `D_GLOBAL=32, D_CAND=24, D_IN=56, K_MULTIPV=8`, `1,563,945` bytes, SHA-256 `DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962`) **MUST NOT be modified, re-exported, or shape-altered**.
   - Every feature, mask, and `PolicyNet`/`ValueNet` fix MUST load `cycle_3.pt` with `strict=True` and `weights_only=True` and preserve 100% argmax/logit parity on valid finite inputs.
2. **100% Test Suite Pass (`0 failed, 0 skipped`)**:
   - All existing pytest suites (`tests/test_arena.py`, `tests/test_bm_and_banter.py`, `tests/test_policy.py`, `tests/test_probe_banter.py`, `tests/test_server_concurrency.py`, `tests/test_uci_pool.py`) PLUS new regression tests for every P0/P1 contract change MUST pass `0 failed, 0 skipped` (`python -m pytest -q`) with **0 leftover `stockfish.exe` / `stockfish` processes**.
   - **Baseline Pytest Failure Resolution (`tests/test_policy.py:317`, `3.161 ms > 2.0 ms`)**: Assigned to **HF1-A** (under `T-033`). Switch the benchmark block (`L276-285`) to `policy_net.eval()` + `with torch.inference_mode():` (restoring `policy_net.train()` before `L292` `loss.backward()`), measure median (`p50`) single-item latency across 200 runs, and raise the Windows laptop-WDDM latency cap from `2.0 ms` to `5.0 ms` while keeping `peak_vram_mb < 2048.0`.
3. **Strict Legal FIDE Chess Only**: Zero illegal moves, zero illegal-move memes, zero unguarded `board.is_valid()` crashes.
4. **Zero File Overlap Across Parallel Workpacks**: Every file is owned by **exactly one** workpack (`HF1-A`, `HF1-B`, `HF1-C`, `HF2-A`, `HF2-B`, `HF2-C`; see §3).

---

## 2. Binding Arbitration Decisions (`CQ-01` .. `CQ-09`)

### `CQ-01` — 2-vCPU HF Spaces Stockfish/PyTorch Budget vs 3000+ Elo Strength & Latency
- **Tickets**: `T-003`, `T-005`, `T-006`, `T-007`, `T-022`, `T-042`, `T-043`
- **Decision**:
  1. **Process & Thread Pinning (HF 2-vCPU Standard)**:
     - `STOCKFISH_POOL_WORKERS=2` (canonical env var; `server.py` reads `STOCKFISH_POOL_WORKERS` first, falls back to `STOCKFISH_POOL_SIZE`, default `"2"`). Each worker uses `threads_per_worker=1`, `hash_mb=32` (2 threads / 64 MB hash total — zero CFS thrash).
     - PyTorch CPU threads: `TORCH_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2` (empirically 2.37x faster p50 `0.874 ms` and 2.85x faster p99 `2.523 ms` vs 8 threads on `cycle_3.pt`, and inference runs `<1.5 ms` sequentially after Stockfish returns). In `server.py` lifespan, when `state.device.type == "cpu"`, call `torch.set_num_threads(_env_int("TORCH_NUM_THREADS", 2, min_val=1, max_val=8))` and `torch.set_num_interop_threads(1)` (inside `try/except RuntimeError`).
  2. **Live Search Budgets (Preserving 3000+ Elo Serious Mode & WAC)**:
     - **Serious Mode / Shark Lock (`live_mode=True`)**: Keep `SERIOUS_DEPTH_CAP=18` and `compute_serious_movetime_ms(agent_rem_s, inc_s)` (up to `1500 ms` timed). When untimed (`agent_rem_s is None` in `live_mode=True`), use `depth=SERIOUS_DEPTH_CAP (18), movetime_ms=800` (fixing `T-006`). When `live_mode=False`, preserve `nodes=PC_TRAIN_ROOT_NODES (24000)` so `test_serious_mode_focused_multipv1_and_antidraw_escalation` passes unchanged.
     - **Root MultiPV=8 (`live_mode=True`)**: Derive `agent_rem_s` from `eff_clock` (`T-006`). When untimed (`agent_rem_s is None`), use `movetime_ms=LIVE_ROOT_MOVETIME_MAX_MS (350)` instead of `24000` nodes. Pre-empt MultiPV=8 right at `ragebait_agent.py:936` whenever `board.halfmove_clock >= HALFMOVE_GUARD_HARD (70)` (run focused MultiPV=1 directly).
     - **Live Poisoned-Candy (`T-005`)**: In `live_mode=True`, **SKIP** Poisoned-Candy whenever `agent_rem_s is not None and agent_rem_s < 30.0`. Otherwise cap live PC to `max_candidates=3`, `child_nodes=4000`, `bait_nodes=2500`, and a shared wall-clock deadline of **`<= 400 ms`** across all candidates (break early on deadline). Keep offline/training `PC_TRAIN_*` constants untouched so `test_uci_pool.py` benchmark passes.
     - **Anti-Draw Escalation (`T-005`)**: Cap anti-draw MultiPV=3 re-search at `movetime_ms=min(400, max(150, mt_ms // 3))`.
     - **Emergency Blitz (`agent_rem_s < 15.0s`, `T-022`)**: In `server.py`, when `eff_bot_clock < EMERGENCY_BLITZ_SEC (15.0)`, skip live Stockfish `observe_opponent_move()` search if `< 5.0s` (or downscale to `observe_nodes=2500` for `5.0..15.0s`), and subtract elapsed `compute_s` from `delay_s` before returning.
     - **WAC Override (`is_wac=True`, `T-007`)**: Clamp `wac_depth = min(wac_depth, WAC_DEPTH_MAX)` (`18`); apply `movetime_ms=max(WAC_MOVETIME_MIN_MS, 2500)` when `nodes_override is None and depth_override is None` (preserving explicit `depth_override=16` in `test_wac_always_uses_focused_multipv1`). Short-circuit return `AgentDecision` immediately after `analyze_multipv` without mutating per-game counters (`_bot_moves_made`, `opening_name`, `bot_mood`, `last_decision`) or allocating PyTorch tensors.
  3. **Timeouts, Crash Recovery & Graceful Shutdown (`T-002`, `T-003`, `T-043`)**:
     - `StockfishEngine._readline(timeout_s)`: enforce `startup_timeout_s=10.0` / `command_timeout_s=15.0` cross-platform (`selectors.DefaultSelector` on POSIX; watchdog timer + `stop`/kill on Windows). On EOF or timeout, set `self._closed = True`, capture bounded stderr tail (up to 4 KB) for diagnostics, terminate/reap process, and raise `TimeoutError`/`RuntimeError`.
     - Decouple `StockfishEngine.close()` from `self._lock` via `_close_lock` so close never deadlocks behind an active search; always terminate/reap whenever `proc.poll() is None` (never gate on `proc.stdin is not None`).
     - `StockfishEngine.pid` returns `self._proc.pid` ONLY when `self.is_alive` is `True`; `StockfishPool.worker_pids` filters `e.is_alive and e.pid is not None`.
     - `StockfishPool.acquire(timeout: float = 12.0)`: enforce `self._available.get(timeout=timeout)` -> raise `TimeoutError` (mapped by `server.py` to HTTP `503` with `Retry-After: 2`). Check `eng.is_alive` before yielding and before re-enqueueing; if dead, close and respawn a fresh worker (1 retry; on failure leave slot unreplaced so `/api/health` flips to `503`).
     - `StockfishPool.close()`: close all workers in parallel (`quit` -> wait `1.5s` -> `terminate` -> wait `1.0s` -> `kill` -> guaranteed `<= 3.0s`).
     - `server.py`: bound queued engine turns with `asyncio.Semaphore(pool_size * 4)` (excess immediately returns `503 Retry-After: 2`), run engine turns on a dedicated `ThreadPoolExecutor(max_workers=max(4, pool_size * 2))`, make `GET /` `async def index()`, and cache incremental SAN moves on `GameSession` so `_build_pgn()` is O(N) string join.
     - `Dockerfile`: add `--timeout-graceful-shutdown 6 --limit-concurrency 128` to uvicorn `CMD`.

---

### `CQ-02` — Strict Fog-of-War vs Live UX, `Ctrl+Shift+D` Debug & Pytest Contract
- **Tickets**: `T-063`, `T-067`, `T-068`, `T-069`, `T-070`, `T-071`, `T-072`
- **Decision (EXACT BINDING `server.py <-> web/app.js` JSON CONTRACT)**:
  1. **Live Match Responses (`game_over == False` and `include_autopsy == False`)** — returned by `POST /api/new_game`, `POST /api/move`, `POST /api/mode`, `GET /api/session/{session_id}`:
     - **INCLUDED (Fog-Safe Fields ONLY)**:
       - `session_id`, `game_id`, `session_token` (issued on `/api/new_game`)
       - `fen`, `legal_dests`, `human_color`, `mode` (`"ragebait" | "serious"`)
       - `serious_mode`: **`bool(session.mode == "serious")`** ONLY while live — NEVER exposes internal Bayesian `shark_lock`! (`T-069`)
       - `bot_mood`: when `session.mode == "serious"`, `"serious"`; when `session.mode == "ragebait"`, map any internal `"serious"` mood to `"predator"` so live DOM/JSON NEVER leaks hidden `shark_lock`! Allowed set: `("smug", "scheming", "mocking", "predator", "serious", "sadistic_bm")`.
       - `opening_name` (public opening classification)
       - `cadence_delay_sec` and `bot_delay_sec` (identical float clamped `[0.0, 4.5]`, driving visual think animation WITHOUT exposing `clock_regime` or `clock_tell`)
       - `player_blunder`: `bool` (server-computed `True` iff human's last move suffered `>= 150 cp` clamped adverse swing — drives blunder SFX/shake without leaking `eval_cp`!)
       - `banter`: `{"text": str, "mood": str, "ply": int}` or `None` (strictly Fog-of-War sanitized per `CQ-03`; `mood` uses the Fog-safe mapped mood)
       - `captured`: `{"white": [...], "black": [...], "material_diff": int}`
       - `bot_move_uci`, `bot_move_san`, `human_move_san` (when present)
       - `human_clock_sec`, `bot_clock_sec` (server-authoritative)
       - `pgn` (fast O(N) cached PGN string — keeps Safari Share Humiliation synchronous per `T-077`)
       - `move_history`: list of `{"ply": int, "side": "human"|"bot", "uci": str, "san": str}` (**NO `eval_cp` key while live!**)
       - `game_over` (`False`), `result` (`"*"`), `termination` (`None`)
     - **STRICTLY OMITTED while live (`game_over == False` and `include_autopsy == False`)**:
       - `eval_cp`, `eval_history`, `belief`, `map_tier`, `clock_regime`, `clock_tell`, `traps_sprung`, `bm_promotions_done`, `banter_debug`, `shark_lock_triggered`, `shark_lock_ply`, `internal_serious_mode`, `tell_timeline`, `cadence_log`, `blunder_plies`, `move_history[*].eval_cp`. (Must be absent keys, NOT `null`!)
  2. **Full Autopsy Payload (`_session_snapshot(session, include_autopsy=True)`)** — returned automatically whenever `game_over == True` (on `/api/move`, `/api/resign`, `/api/session/{id}`) AND on-demand via **`GET /api/autopsy/{session_id}`** (called ONLY when user toggles `Ctrl+Shift+D`!):
     - Includes all fields above PLUS:
       - `eval_cp`: `int` (white-perspective centipawns; includes terminal `±10990` on checkmate and `0` on draw)
       - `eval_history`: `list[int]` (always seeded with `[0]` at ply 0 including Black `new_game`, recording EVERY human and bot ply + terminal eval — `T-071`)
       - `move_history`: list of `{"ply": int, "side": str, "uci": str, "san": str, "eval_cp": int, "is_human_blunder": bool}`
       - `blunder_plies`: `list[int]` (1-based plies with clamped human-adverse swing `>= 150 cp`)
       - `belief`: `list[float]` (4-element posterior)
       - `map_tier`: `str` (`"Uncertain"` when `move_count == 0`/uniform prior; else argmax tier)
       - `shark_lock_triggered`: `bool`, `shark_lock_ply`: `Optional[int]`, `internal_serious_mode`: `bool`
       - `clock_regime`: `str`, `clock_tell`: `str`
       - `traps_sprung`: `int`, `bm_promotions_done`: `int`
       - `banter_debug`: `Optional[dict]`
       - `tell_timeline`: `list[dict]` (`{ply, clock_tell, clock_regime, trigger, line_id, mood}`)
       - `cadence_log`: `list[dict]` (`{ply, delay_s, clock_regime}`)
       - `autopsy_available`: `True`
  3. **Resignation Contract (`POST /api/resign`)**:
     - Rejects with HTTP `400` if already `session.resigned or session.board.is_game_over()` (`T-052`).
     - Emits fresh `resignation` banter (`T-063`, `T-072`), updates `session.banter`/`session.banter_debug`/`session.bot_mood`, and returns `_session_snapshot(session, include_autopsy=True)`.
  4. **Frontend `Ctrl+Shift+D` & New Game Reset (`web/app.js`, `T-070`)**:
     - Never fetch `/api/autopsy/{id}` during normal play. On `Ctrl+Shift+D` open (suppressed while `#promo-modal` is open), fetch `GET /api/autopsy/${encodeURIComponent(state.sessionId)}` and render. While `state.autopsyOpen` is `true`, refresh autopsy after each move / `/api/new_game` completion.
     - On `setAutopsyOpen(false)` AND `startNewGame()`: immediately call `clearAutopsyDOM()` wiping `#eval-chart`, `#eval-readout`, `#eval-fill`, `#bar-0..3`/`#pct-0..3`, `#map-tier-badge`, `#metric-*`, `#autopsy-clock-regime`, `#cadence-log`, `#tell-timeline`, `#debug-trigger-panel`, `#autopsy-outcome` to blank/inert placeholders.
     - Reset `state.autopsyEvalVisible = true` on BOTH `startNewGame()` and game-over auto-open, syncing `#eval-bar` and `#toggle-eval-btn` text inside `setAutopsyOpen(true)`.
     - Drive `#serious-pill` and `"RageBaitRL (Serious)"` strictly from `state.mode === "serious"` during live play.
  5. **Pytest Update (`tests/test_server_concurrency.py`, owned by HF1-B)**:
     - Update live `/api/move` assertions to verify Fog-of-War omission (assert `eval_cp`, `eval_history`, `belief`, `map_tier`, `banter_debug`, `clock_regime`, `clock_tell`, `traps_sprung`, `bm_promotions_done` are NOT in live response, and `player_blunder` IS `bool`), while asserting ALL telemetry keys are present in `GET /api/autopsy/{sid}` and post-game `POST /api/resign`!

---

### `CQ-03` — Roast Brutality vs Fog-of-War, FIDE/TOS Cleanliness, Trigger Rate & `transcript_corpus.json`
- **Tickets**: `T-058`, `T-059`, `T-060`, `T-061`, `T-062`, `T-063`, `T-064`, `T-068`
- **Decision**:
  1. **Severity of `T-061`**: Confirmed `DOWNGRADE_TO_P1`, **BINDING `P1`** (mandatory fix in **HF1-C** — zero golf-announcer slop is a ship requirement).
  2. **Live Banter Slot Hygiene (Reconciling Team 03 Blueprints with Fog-of-War `T-068`)**:
     - **ALLOWED in live `banter.text`**: `{move_san}`, `{piece}`, `{square}`, `{promo_piece}`, `{think_sec}` (always formatted `{think_sec}s`, e.g. `4.2s`, NEVER `"{think_sec} seconds"` — player already sees their own clock, so `{think_sec}s` leaks zero hidden AI state).
     - **BANNED in live `banter.text`**: `{cpl_loss}`, `"centipawn(s)"`, `{eval_pawns}`, `{inferred_tier}`! Rewrite ALL `data/humiliation_corpus.json` lines using `team03_roast_comedian.md` Section 3 tone (contractions-first, `<18` words, punchy chess trash-talk, zero corporate/polite praise), substituting qualitative board imagery wherever Team 03's draft blueprints used `{eval_pawns}` or `{inferred_tier}`! Keep full `slots` dict inside `banter_debug` (Autopsy-only).
     - **No Missing-Slot Gibberish (`T-062`)**: Skip templates requiring `{piece}`, `{square}`, or `{move_san}` whenever those keys are absent/empty/defaulted. Forbid `"your {piece}"` in `_BOT_ACTION_TRIGGERS`, forbid `"on/via {move_san}"` and `"down {eval_pawns}"`, and guard `opening_shame` on `ply <= 8 and self.last_opp_move_san` (`T-058`).
     - **Harden Sanitizers (`T-068`)**: Strip case-insensitive global `(?:STYLE|TELL|TRIGGER)[_:][A-Za-z0-9_]*`, `\b(?:shark_lock|serious_mode|clock_tell|centipawns?)\b` in BOTH `src/banter.py:25` and `web/app.js:224-231`.
  3. **Trigger Rate (`85-95%`) & 40-Move Dedup (`T-059`, `T-063`)**:
     - **REJECT** Team 03's 2-ply cooldown proposal (`45-60%`). **KEEP the 85–95% trigger rate** (exact test band `[0.85, 0.96]` in `tests/test_bm_and_banter.py:235-236`) and **`BANTER_DEDUP_WINDOW=40`**.
     - Expand frequent triggers (`inaccuracy_20cp`, `mistake_80cp`, `blunder_200cp`, `check_delivered`, `quiet_move_taunt`) to **`>= 40` unique lines each**.
     - Add triggers: `resignation`, `quiet_move_taunt`, `underpromotion_bm`, `multi_queen_bm`, `clock_panic`, `opening_blunder` (keeping `bm_promotion_farm` as supported trigger/union in `HUMILIATION_TRIGGERS`; HF1-A updates `test_bm_and_banter.py:99` from `== 506` to `>= 500` and `:299,307` to accept `("bm_promotion_farm", "underpromotion_bm", "multi_queen_bm")`).
     - Map all 4 FIDE promotions (`KNIGHT`/`BISHOP`/`ROOK`/`QUEEN`) in `ragebait_agent.py:1801`.
     - **`serious_mode_activated` Fog-of-War Rule**: Emit **at most ONCE** per game ONLY when `mode == "serious"` (NEVER on hidden Bayesian `shark_lock` during `mode == "ragebait"`!); route subsequent quiet moves to `quiet_move_taunt`.
     - **No Cross-Trigger / Opposite Clock-Tell Leaks (`T-059`)**: High-priority triggers (`checkmate_execution`, `bm_promotion_farm`, `underpromotion_bm`, `multi_queen_bm`, `missed_mate`, `hung_piece`, `blunder_200cp`, `resignation`, `serious_mode_activated`) NEVER fall into `_GENERIC_FALLBACK_TRIGGERS` — pick LRU within the same trigger. Restrict clock-tell fallback to `(clock_tell, "any")` ONLY (never cross-match `rage_premove` <-> `long_tank`).
     - Replace polite hardcoded fallback (`banter.py:382`) with 4 sharp zero-slot villain fallbacks (`T-061`).
  4. **Zero-Tolerance FIDE/TOS Guardrails & `data/transcript_corpus.json` (`T-060`, `T-064`)**:
     - **Strip `mined_receipts.mined_snippets`** completely from `data/humiliation_corpus.json` (eliminates lines 122 & 186 slurs/profanity).
     - **HF1-C owns `data/transcript_corpus.json`** (zero overlap): replace `bn_009` (`"Brick check"`), `bn_139` (`"Your opponent is also human"`), fix `bn_150` (`"Comback"`), and remove/rewrite the 22 hardcoded board/clock/stalemate lies and self-owns.
     - Remove `"mittens_psyop"` from `_GENERIC_FALLBACK_TRIGGERS` (set `_GENERIC_FALLBACK_TRIGGERS = ("quiet_move_taunt", "inaccuracy_20cp", "passive_retreat")`) while allowing explicit `trigger_event="mittens_psyop"` calls (e.g. `test_bm_and_banter.py:465`) to fall into `quiet_move_taunt` after exhausting `mittens_psyop` cleanly.
     - Broaden `_validate_no_icbm` -> `_validate_guardrails`: block illegal-move memes (`icbm`, `knook`, `vaticano`, `siberian swipe`, `omnipotent`, `brick`), profanity/slurs/hate/self-harm regexes at load time, and assert in `tests/test_probe_banter.py`.

---

### `CQ-04` — `/api/health` Readiness Contract vs Security Anti-Fingerprinting
- **Tickets**: `T-002`, `T-046`, `T-047`
- **Decision**:
  1. **`GET /api/health` Exact Payload & Status Codes**:
     ```json
     {
       "status": "ok",
       "version": "1.1.0",
       "device": "cpu",
       "cuda": false,
       "stockfish_ok": true,
       "model_sha256": "<64-hex-sha256>"
     }
     ```
     - Return HTTP **`200`** iff `policy_net`, `banter_engine`, `probe_book`, `cadence` are initialized AND `stockfish_ok` (`len(pool.worker_pids) == state.pool_size` using live `is_alive` check) is `True`.
     - Return HTTP **`503`** (`status: "degraded"`) if Stockfish pool or any required component is unhealthy/uninitialized.
     - **OMIT** `weights` (no host/filesystem paths!) and **OMIT** `active_sessions`, `max_sessions`, `engine_pool_size` (no DoS saturation oracle!). Set `Cache-Control: no-store`.
     - Update `tests/test_server_concurrency.py` (`HF1-B`): assert `device`, `model_sha256 == expected_sha`, `stockfish_ok is True`, absence of `weights`/`active_sessions`/`engine_pool_size`, HTTP `503` when pool degraded, and verify TTL expiry via `server.state.store.count() == 0` + `GET /api/session/{sid} -> 404`.
  2. **Disable Public API Docs (`T-046`)**: Set `docs_url=None, redoc_url=None, openapi_url=None` by default (`ENABLE_API_DOCS=1` opt-in).

---

### `CQ-05` — Security Hardening vs HF Spaces Iframe & Concurrency Pytest Compatibility
- **Tickets**: `T-022`, `T-039`, `T-044`, `T-045`, `T-049`, `T-051`, `T-053`
- **Decision**:
  1. **Session Quotas, Per-IP Rate Limits & Atomic Checkout (`T-039`)**:
     - Client IP from `request.client.host or "unknown"` (uvicorn `--proxy-headers --forwarded-allow-ips='*'`).
     - Global `MAX_SESSIONS=64` (env `MAX_SESSIONS`, clamped `[1, 512]`); per-IP cap **`MAX_SESSIONS_PER_IP=8`** (env `MAX_SESSIONS_PER_IP`, clamped `[1, 64]` — supports 4-thread concurrency tests & NAT classrooms while blocking 64-session global eviction floods).
     - **Eviction Policy**: (a) evict expired sessions first (live TTL `1800s`, **finished-game TTL `120s`**); (b) if caller IP is at `MAX_SESSIONS_PER_IP`, evict same-IP oldest finished then oldest idle (else `429 Retry-After: 5`); (c) if global `MAX_SESSIONS` is full, evict oldest finished globally first, else oldest idle owned by same IP (or idle `> 300s`); NEVER let one IP evict another IP's active live game (return `503 Retry-After: 10`).
     - **Per-IP Sliding-Window Rate Limits**: `/api/new_game` = **`20 / 60s`** (env `RATE_LIMIT_NEW_GAME_PER_MIN`), `/api/move` = **`90 / 60s`** (env `RATE_LIMIT_MOVE_PER_MIN`), read/mode/resign/autopsy = **`60 / 60s`** -> excess returns `429 Retry-After`.
     - Replace `store.get()` TOCTOU gap with atomic `in_use` refcount via `store.checkout(sid)` context manager so `add()`/`evict_expired()` never evicts an active or waited-on session.
  2. **Body Size Cap (`T-044`)**: Pure ASGI middleware wrapping `app` enforcing **`32768` bytes (`32 KB`)** on BOTH `Content-Length` AND streaming `receive()` chunks -> HTTP **`413 Payload Too Large`**.
  3. **CORS & HF-Iframe-Safe CSP (`T-045`)**:
     - Keep same-origin default (NO wildcard `CORSMiddleware`).
     - **NEVER set `X-Frame-Options: DENY` or `SAMEORIGIN`!**
     - Set on all responses:
       - `X-Content-Type-Options: nosniff`
       - `Referrer-Policy: no-referrer`
       - `Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()`
       - `Content-Security-Policy`: `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'self' https://huggingface.co https://*.hf.space` (configurable `frame-ancestors` via `CSP_FRAME_ANCESTORS`).
     - Set `Cache-Control: no-store` on all `/api/*` routes.
  4. **Session Token & Filename Hygiene (`T-049`, P1 Hybrid)**:
     - `server.py` issues per-session `session_token = secrets.token_urlsafe(24)` in `/api/new_game`, validates `X-Session-Token` via `hmac.compare_digest` whenever the header is supplied (`403` on mismatch) OR strictly when `REQUIRE_SESSION_TOKEN=1` (preserves backward-compat GET routes for existing tests while providing header-authenticated HF-iframe-safe protection).
     - `web/app.js` stores `state.sessionToken`, sends `X-Session-Token` on every API fetch, validates `sessionId` against `/^[A-Za-z0-9_-]{1,64}$/` + wraps all URL paths with `encodeURIComponent(state.sessionId)` (`T-051`), and exports PGN as **`ragebait_match.pgn`** (never embedding `sessionId`!).
  5. **Server-Authoritative Clocks (`T-051`, `T-022`)**:
     - Track `session.human_clock_sec`, `session.bot_clock_sec`, `session.turn_started_mono = time.monotonic()` server-side; clamp client `human_move_time_sec` to `[0.0, min(time_control_sec, max(srv_elapsed + 1.5, 5.0))]` (allowing fast test fixtures while preventing 86400s spoofing); deduct server-tracked elapsed time + add `increment_sec` on both human and bot turns; flag `time_forfeit` when clock reaches `0.0`.
  6. **Pydantic `extra="forbid"` (`T-053`)**: Kept `P2-Deferred` (trivial 2-line opportunistic cleanup allowed in `server.py`).

---

### `CQ-06` — Endgame BM Entertainment vs Forced-Mate Clinical Conversion & Shark Safety
- **Tickets**: `T-008`, `T-009`, `T-010`, `T-011`, `T-012`, `T-013`, `T-014`
- **Decision**:
  1. **Split `hard_draw` vs `soft_rep2` (`T-008`, `T-009`)**:
     - `hard_draw`: `is_stalemate` OR `is_insufficient_material` OR explicit `K+N+N vs K` check OR `is_repetition(3)` OR `can_claim_threefold_repetition()` OR `(not is_checkmate() and (is_fifty_moves() or can_claim_fifty_moves()))`.
     - `soft_rep2`: `is_repetition(2) and not hard_draw`.
     - Mask non-PV1 `hard_draw` whenever `v1 > 0` (or `v1 >= -15` and `shark_prob < SHARK_LOCK_ENTER`). When `hard_draw[0]` is True while winning, substitute ONLY with `c.score_cp > 0` (never trade `0 cp` draw for `-40 cp`); if all MultiPV candidates draw while `v1 >= 150`, scan remaining `board.legal_moves` for a non-drawing move.
     - When `soft_rep2[0]` is True and `v1 >= 150`: substitute PV1 ONLY if the alternative is non-draw AND preserves a decisive advantage:
       - If `v1 >= MATE_SCORE_BASE`: require `(c.mate_in is not None and c.mate_in > 0)` OR `c.score_cp >= 500`.
       - Else if `v1 >= 500`: require `c.score_cp >= 300` (preserves `test_policy.py:600` sharp `780 -> 500` non-draw test while blocking `600 -> 0/-40` blunders!).
       - Else (`150 <= v1 < 500`): require `c.score_cp >= max(150.0, v1 - max(100.0, delta_max))`.
  2. **Zero Missed Mate-in-1 & Safe Endgame BM (`T-010`, `T-011`, `T-012`, `T-013`)**:
     - **NEVER skip Mate-in-1**: Gate `bm_farm_ok` on `(candidates[0].mate_in != 1)` AND `(self.ply_first_700 is None or (ply - self.ply_first_700) <= BM_MAX_PLIES_SINCE_700)` AND `not shark_lock` AND `shark_prob < BM_MAX_SHARK_PROB` AND `board.halfmove_clock < BM_FARM_MAX_HALFMOVE` AND `bm_promotions_done < BM_FARM_MAX_PROMOS`.
     - Inside `_select_bm_farm_candidate`: if `forced_mate_root`, require `post_mate_in is not None and post_mate_in > 0` (never drop forced mate to non-mate); reject promotions/pushes with negative SEE (`SEE < 0`, preventing hanging promoted Queens to enemy Rooks); cap extra Stockfish calls to `<= 3`.
     - Update the 3 M1 FENs in `tests/test_bm_and_banter.py:244,245,257` (HF1-A) to crushing non-M1 (`M2`/`M3`, `>= +900 cp`) FENs so all 15 BM farming positions verify safe `=Q`/`=N`/passed-pawn farming AND add an explicit zero-missed-M1 regression test.
     - **`mate_le_5` & `bm_eligible` (`T-011`)**: Never mark slower mates `bm_eligible` when `0 < candidates[0].mate_in <= 2`; gate `mate_le_5` behind an actual style motif (`is_underpromotion_knight`, `is_en_passant`, or `is_style_sac`); when `forced_mate_root` is True, set `eval_bm_ok = mate_le_5` (no non-mate `+650 cp` overriding forced mate).
     - **Forbid `=R`/`=B` Underpromotions (`T-012`)**: Exclude `=R`/`=B` from `bm_eligible` and set `underpromo_ok=False` for `=R`/`=B` unless matching `=Q` stalemates/is strictly inferior; prefer `=Q` over tied `=R`.
     - **Halfmove Cutoff (`T-013`)**: Align `BM_MAX_HALFMOVE = 35` in `src/config.py:310` and drop `forced_mate_root` qualifier at `ragebait_agent.py:1107`.
     - **Ratchet Peak Latching (`T-014`)**: Disable `RATCHET_MAX_DROP_CP` drop trigger while `v1 >= 500.0` or `v1 >= MATE_SCORE_BASE`, and defer `_update_confirmed_peak` until after any focused MultiPV=1 re-search.

---

### `CQ-07` — Bayesian Shark-Lock Sensitivity vs Club False Positives & Mobile Clock Drift
- **Tickets**: `T-019`, `T-020`, `T-024`, `T-025`
- **Decision (Verified Against All Existing Bayesian Pytest Invariants)**:
  1. **Garbage-Time Gate (`T-019`)**:
     - Keep `BAYES_EVAL_INFO_MIN = 0.50` for normal dead-lost blunder suppression so `test_bayesian_jacobian_garbage_time_gate` (`-750 cp`, `400 cp` blunder -> `nontrivial_deltas` untouched) passes 100%.
     - **Override 1 (Winning Blunder / Missed Mate)**: Whenever `delta_eff >= 80.0`, force `garbage_time = False` (`omega_pos = max(omega_pos, 0.5)`) so locked Sharks missing M1 update CPL and advance `shark_exit_streak`.
     - **Override 2 (Losing Sandbagger Precision)**: Whenever `opp_best_cp > -950.0` AND `raw_cpl <= 8.0` AND `not in_book` AND `not is_forced_or_recapture` AND `eval_info >= 0.12`, allow CUSUM ingestion AND smooth scaled update `omega_pos = min(1.0, eval_info / 0.50)`.
     - **Override 3 (Clock Coupling)**: Gate `log_p_clk` OFF whenever `omega_pos == 0.0`.
  2. **CUSUM & Club False-Positive Reduction (`T-020`)**:
     - Add `and (not in_book)` at `src/bayesian_profiler.py:435` (stops 7 opening book moves from locking Shark at 92.9%).
     - Calibrate `CUSUM_TAC_GAMMA_MIN = 1.10` (`gap12 >= 132 cp`, preserving `test_policy.py:160` Trigger A `gamma = 1.167`!), `CUSUM_TAC_COUNT_MIN = 4`, `CUSUM_TAC_WINDOW = 5`; keep `CUSUM_POS_WINDOW = 7, CUSUM_POS_MEAN_CP = 4.0` (preserving Trigger B!).
     - Widen `CP_MIX_BETA[3]` from `(1.5, 8.0, 65.0)` to `(2.2, 10.5, 75.0)`.
     - Keep `(SHARK_LOCK_ENTER, SHARK_LOCK_EXIT, SHARK_LOCK_EXIT_STREAK) = (0.55, 0.35, 2)` (preserving `test_uci_pool.py:127`), and require EITHER `cusum_triggered` OR `p_shark >= 0.72` OR **`2` consecutive non-trivial moves with `p_shark >= SHARK_LOCK_ENTER (0.55)`** to enter `shark_lock` (eliminating single-move Club spikes while locking true Sharks promptly!).
  3. **Mobile Clock Drift & Domain Guards (`T-024`, `T-025`)**:
     - Delay `CLOCK_CADENCE_MOVE` from `9` to `13` (require `len(self._mid_move_times) >= 5`), smooth `CLOCK_MU_MID` to `(-4.86, -4.78, -4.82, -4.75)`, reduce `CLOCK_WEIGHT_HUMAN` from `0.35` to `0.12`.
     - Add finite positive domain checks in `bayesian_profiler.py` & `cadence.py`; keep `CadenceController.compute_bot_delay()` returning `float` (preserving `tests/test_probe_banter.py:134-159`) and add `compute_bot_regime_and_delay() -> tuple[str, float]` called by `RageBaitAgent.select_move()` (`T-021`).

---

### `CQ-08` — HF Spaces Packaging, Port 7860 Standard & Non-LFS Clean Staging
- **Tickets**: `T-056`, `T-091`, `T-092`, `T-093`, `T-094`, `T-095`, `T-096`, `T-097`, `T-098`, `T-099`
- **Decision**:
  1. **Unified Port `7860`**: `README.md` (`sdk: docker`, `app_port: 7860`), `Dockerfile` (`ENV PORT=7860`, `EXPOSE 7860`), `docker-compose.yml` (`"7860:7860"`), and `server.py` CLI `main()` (`HOST` default `127.0.0.1`, `PORT` default `7860` via safe `_env_int`).
  2. **Container Hardening (`Dockerfile` & `docker-compose.yml`)**:
     - Pin `FROM python:3.12-slim-bookworm`. Install `stockfish` via `apt-get` WITHOUT `curl`; add build-time UCI check (`printf 'uci\nquit\n' | /usr/games/stockfish | grep -q '^uciok$'`); use Python stdlib `urllib.request` `HEALTHCHECK` probing `http://127.0.0.1:${PORT:-7860}/api/health` with `--start-period=30s`.
     - Create UID `1000` (`useradd -m -u 1000 user`) BEFORE `COPY`, set `ENV HOME=/home/user XDG_CACHE_HOME=/tmp/.cache TORCH_HOME=/tmp/.cache/torch TMPDIR=/tmp PATH="/home/user/.local/bin:/usr/games:${PATH}"`, use `COPY --chown=1000:1000` in least-volatile order (`requirements-hf.txt` -> `models/ragebait_policy_cycle_3.pt` -> `data/humiliation_corpus.json` & `data/transcript_corpus.json` -> `web/` -> `src/` -> `server.py`; omit `data/elo_tilt_stats.json`), run `USER 1000`.
     - `docker-compose.yml`: add `read_only: true`, `tmpfs: [/tmp]`, `cpus: "2.0"`, 2-vCPU env vars, `127.0.0.1:7860` healthcheck.
  3. **Minimal CPU Dependencies (`T-094`)**: Create `requirements-hf.txt` (runtime-only: `chess>=1.11.2`, `numpy`, `fastapi`, `uvicorn`, `pydantic`; CPU `torch` wheel index in `Dockerfile`; drop `pytest`, `httpx`, `python-chess` 1.999 stub, CUDA `cu126`). Fix `requirements.txt:7` to `chess>=1.11.2`.
  4. **Non-LFS Clean Staging Bundle (`T-098`, `T-099`)**: `cycle_3.pt` is `1.491 MB` (< 15% of HF's 10 MB non-LFS limit) and 0 git blobs exceed 10 MB -> **DO NOT add Git LFS `.gitattributes`**. Build `scripts/prep_hf_deploy.ps1` (**HF2-B**) using a strict allowlist (`README.md`, `Dockerfile`, `.dockerignore`, `requirements-hf.txt`, `server.py`, `src/*.py`, `web/**/*`, `data/humiliation_corpus.json`, `data/transcript_corpus.json`, `models/ragebait_policy_cycle_3.pt`), asserting every staged file `< 10 MB`, exact `cycle_3.pt` SHA-256, valid `README.md` YAML frontmatter, and zero `bin/stockfish.exe`, unused `.pt`, `artifacts/`, `scripts/`, `tests/`, `SWARM_*.md`, `.env*`, `*.log`, or `c:\Users\` path strings. Update `.gitignore` (**HF2-A**) with `*.log`, `*.pyo`, `.env`, `.env.*`, `dist/`.

---

### `CQ-09` — Checkpoint Invariant & `weights_only=True`
- **Tickets**: `T-027`, `T-028`, `T-029`, `T-030`, `T-031`, `T-032`, `T-033`, `T-034`, `T-050`
- **Decision**:
  - Switch `src/policy_net.py:331` to `torch.load(str(path), map_location=dev, weights_only=True)` (independently confirmed to load `cycle_3.pt` cleanly).
  - Add **opt-in** `EXPECTED_WEIGHTS_SHA256` verification in `server.py:442-443` (never hardcode unconditionally so test checkpoints & `WEIGHTS_PATH` overrides keep working).
  - Apply all `PolicyNet`/`ValueNet`/`features.py` mask & `NaN` sanitizers (`T-027`..`T-033`, `T-050`) with zero tensor-shape change (`D_GLOBAL=32, D_CAND=24, D_IN=56, K_MULTIPV=8`). In `RageBaitAgent.__init__`, call `.eval()` + `requires_grad_(False)` ONLY when loading a checkpoint for inference (do not mutate externally passed training models), and use `with torch.inference_mode():` inside `select_move()`.

---

## 3. Strict Non-Overlapping Workpack File Ownership Matrix

| Workpack | Agent | Exclusive Owned Files (ZERO Overlap) | Primary Tickets (`P0` / `P1`) |
|---|---|---|---|
| **HF1-A** | `@hf1-engine-cpu-fix` | `src/config.py`, `src/uci_pool.py`, `src/bayesian_profiler.py`, `src/cadence.py`, `src/probe_book.py`, `src/policy_net.py`, `src/features.py`, `src/ragebait_agent.py`, `tests/test_bm_and_banter.py`, `tests/test_policy.py`, `tests/test_uci_pool.py` | **14 P0 / 17 P1** (+ engine-side slices of `T-041`, `T-058`, `T-063`) |
| **HF1-B** | `@hf1-security-backend-fix` | `server.py`, `tests/test_server_concurrency.py` | **6 P0 / 13 P1** (+ server-side slices of `T-002`, `T-003`, `T-022`, `T-034`, `T-063`) |
| **HF1-C** | `@hf1-roast-ui-fix` | `data/humiliation_corpus.json`, `data/transcript_corpus.json`, `src/banter.py`, `web/index.html`, `web/styles.css`, `web/app.js`, `web/sfx.js`, `tests/test_probe_banter.py` | **4 P0 / 16 P1** (+ UI-side slices of `T-049`, `T-051`, `T-067`, `T-069`, `T-071`, `T-072`) |
| **HF2-A** | `@hf2-docker-packager` | `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements-hf.txt`, `requirements.txt`, `README.md`, `HOSTING_HF.md`, `HOSTING.md`, `.gitignore` | **3 P0 / 3 P1** (+ Docker/env slices of `T-003`, `T-042`, `T-044`, `T-095`, `T-099`) |
| **HF2-B** | `@hf2-deploy-ops` | `scripts/prep_hf_deploy.ps1` | **0 P0 / 2 P1** |
| **HF2-C** | `@hf2-shipgate-qa` | `artifacts/hf_shipgate_report.json`, `artifacts/final-gui-hf-desktop.png`, `artifacts/final-gui-hf-mobile.png` | End-to-end verification of all **78** P0/P1 fixes (`0 failed, 0 skipped`, `0` zombies) |

---

## 4. Complete Binding Disposition Table (`T-001` .. `T-099`)

> Every deduplicated ticket `T-001..T-099` has a final binding severity (`P0`, `P1`, `P2-Deferred`, or `Rejected/FalsePos`) and schedule. Primary Workpack owns the ticket's core fix; `Co-Slices` indicates strictly non-overlapping edits on another workpack's exclusive files.

| ID | Repro Status | Binding Sev | Schedule (Primary / Co-Slices) | Binding Arbitration Rationale & Exact Requirement |
|---|---|---|---|---|
| `T-001` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Parse `upperbound`/`lowerbound` in `uci_pool.py`; prefer highest complete exact depth per `(depth, rank)`; lock `multipv=1` to `bestmove_uci`. |
| `T-002` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` *(co: `HF1-B` via `T-047`)* | Guard `board.is_valid()`, mark `_closed=True` on EOF, gate `pid`/`worker_pids` on `is_alive`, respawn dead worker in `StockfishPool.acquire()`. |
| `T-003` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` *(co: `HF1-B` via `T-043`, `HF2-A` via `T-092`)* | Enforce `command_timeout_s`/`startup_timeout_s` & `acquire(timeout=12.0)`, decouple `_close_lock`, always reap when `poll() is None`, parallel close `<=3s`, bounded stderr capture (`CQ-01`). |
| `T-004` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Replace default `PC_TRAIN_ROOT_NODES` with private `_UNSET = object()` sentinel in `analyze_multipv()`. |
| `T-005` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Skip live PC when `agent_rem_s < 30s`, cap live PC to `<=3` cands (`4000`/`2500` nodes) + `<=400ms` deadline, pre-empt MultiPV=8 at `HMC>=70`, cap anti-draw at `min(400, max(150, mt_ms//3))` (`CQ-01`). |
| `T-006` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Derive `agent_rem_s` from `eff_clock`; assign explicit untimed live budgets (`350ms` root MultiPV=8, `depth=18, movetime_ms=800` Serious/Shark) (`CQ-01`). |
| `T-007` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Clamp `wac_depth <= 18`, bound uncapped WAC with `movetime_ms=2500` (keeping explicit `depth_override`), short-circuit return before state mutation/tensors (`CQ-01`). |
| `T-008` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Split `hard_draw` vs `soft_rep2`; enforce decisive-advantage/mate-preservation bounds on `soft_rep2` and `score_cp > 0` on `hard_draw` (`CQ-06`). |
| `T-009` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Add 50-move draw & `K+N+N vs K` to `hard_draw`, mask non-PV1 hard draws whenever `v1 > 0`, scan remaining legal moves if all MultiPV=8 draw (`CQ-06`). |
| `T-010` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Never skip M1 (`mate_in != 1`), enforce `BM_MAX_PLIES_SINCE_700`, preserve forced mate, reject `SEE < 0` hangs, cap extra SF calls `<=3`, update 3 M1 FENs in `test_bm_and_banter.py` (`CQ-06`). |
| `T-011` | Confirmed | **`P1`** | `Team HF-1 (HF1-A)` | Never mark slower mates `bm_eligible` when PV1 `mate_in <= 2`; gate `mate_le_5` behind actual style motifs; require forced mate when `forced_mate_root` (`CQ-06`). |
| `T-012` | Confirmed | **`P1`** | `Team HF-1 (HF1-A)` | Forbid `=R`/`=B` underpromotions in `bm_eligible`/`safe_mask` unless `=Q` stalemates/is inferior; prefer `=Q` over tied `=R` (`CQ-06`). |
| `T-013` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Align `BM_MAX_HALFMOVE=35` in `config.py` and drop `forced_mate_root` qualifier at `ragebait_agent.py:1107` (`CQ-06`). |
| `T-014` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Disable `RATCHET_MAX_DROP_CP` drop trigger while `v1 >= 500` or forced mate; defer `_update_confirmed_peak` until after MultiPV=1 re-search (`CQ-06`). |
| `T-015` | Disproved vs Spec | **`Rejected/FalsePos`** | `None (Rejected)` | `min(25.0, best_eval_cp - 500.0)` is the intentional Section 5.3 monotone safety floor (`V_chosen >= +500 cp` when `V_1 >= +500 cp`), explicitly asserted by `tests/test_policy.py:389` and `tests/test_uci_pool.py:147`. `NaN` handling is covered in `T-030`. |
| `T-016` | P2 | **`P2-Deferred`** | `Deferred` | Minor `is_bm_promo_move` Shark/HMC guard (trivial 3-line opportunistic cleanup allowed in `HF1-A` while editing `ragebait_agent.py`). |
| `T-017` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Fix all 4 `ProbeBook` bugs: add `side: chess.Color`, index only `board.turn == line.side`, enforce `map_tier in target_tiers`, RNG tie-break, fix illegal/false trap replies & validate in `verify_all_lines()`. |
| `T-018` | P2 | **`P2-Deferred`** | `Deferred` | Bongcloud disabled in production; `eval_cp=v1` / RNG forwarding handled in `T-017`; `is_book_move()` deferred. |
| `T-019` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Override `garbage_time=False` on `delta_eff >= 80`, enable losing sandbagger CUSUM/scaled update (`best_cp > -950, raw_cpl <= 8, eval_info >= 0.12`), gate `log_p_clk` off when `omega_pos == 0` (`CQ-07`). |
| `T-020` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Exclude `in_book=True` from CUSUM, tune `CUSUM_TAC_GAMMA_MIN=1.10`/`COUNT_MIN=4`, widen `CP_MIX_BETA[3]=(2.2,10.5,75.0)`, require `>=0.72` or 2-move confirm at `>=0.55` (`CQ-07`). |
| `T-021` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Pass populated dict (all 6 fields) from `select_move()` to new `CadenceController.compute_bot_regime_and_delay() -> tuple[str, float]` (keep `compute_bot_delay()` returning `float` for test compat). |
| `T-022` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` *(co: `HF1-B` via `T-051`)* | Clamp non-finite/`<=0` clock to `0.0s`, scale `<15s` delay `<= min(0.05, 0.20 * clock)`, drop `0.10s` fallback floor, subtract `compute_s` from `delay_s` (`CQ-01`, `CQ-05`). |
| `T-023` | Confirmed | **`P1`** | `Team HF-1 (HF1-A)` | Gate `classify_clock_tell()` on finite positive `move_time_sec`/`base_time_sec` (not `state.clock_active`) and pass all 5 omitted kwargs (`opp_rem_sec`, `prev_opp_cpl_cp`, `blunder_streak`, `ply`, `best_eval_cp`). |
| `T-024` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Delay `CLOCK_CADENCE_MOVE=13` (`len >= 5`), smooth `CLOCK_MU_MID=(-4.86,-4.78,-4.82,-4.75)`, reduce `CLOCK_WEIGHT_HUMAN=0.12` (`CQ-07`). |
| `T-025` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Enforce finite positive domain & untimed guards in `bayesian_profiler.py` & `cadence.py` (prevent `ValueError`/`NaN` crashes). |
| `T-026` | P2 | **`P2-Deferred`** | `Deferred` | Rolling `_move_times` window & Beg/Int 85-CPL retuning deferred (retuning risks disturbing `test_policy.py` 4-tier separation). |
| `T-027` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Fall back to `v_bool` in `_masked_distribution` and intersect `safe_mask & v_bool` in `forward()` (never pick invalid padded slot; `CQ-09`). |
| `T-028` | Confirmed | **`P0`** | `Team HF-1 (HF1-A)` | Apply `torch.nan_to_num(x, 0.0, 0.0, 0.0)` and zero `~v_mask` rows before `cand_encoder`, attention, and value pooling (`CQ-09`). |
| `T-029` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Clamp finite logits `.clamp(-50.0, 50.0)` and fix `bad_row` `log_probs_all` in `policy_net.py`. |
| `T-030` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Add `NaN`/finite guards in `config.py` (`compute_delta_max`, `win_prob`) and `features.py` (`_clip`, `_is_sound_sacrifice`, sanitized `probs` for `entropy`/`expected_elo`). |
| `T-031` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Align `features._estimate_ply` with `max(len(board.move_stack), fen_ply)`. |
| `T-032` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Deduplicate candidates by `uci` and cap `[:K_MULTIPV]` after root search + mark duplicate slots `valid_mask[i]=False` in `features.py`. |
| `T-033` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-A)` | Call `.eval()` + `requires_grad_(False)` on inference-loaded nets in `RageBaitAgent.__init__`, use `torch.inference_mode()` in `select_move()`, and fix `tests/test_policy.py:317` baseline CUDA latency flake (§1.2). |
| `T-034` | Confirmed | **`P1`** | `Team HF-1 (HF1-A)` *(co: `HF1-B`)* | Switch `policy_net.py:331` to `weights_only=True`; add opt-in `EXPECTED_WEIGHTS_SHA256` check in `server.py` (`CQ-09`). |
| `T-035` | P2 | **`P2-Deferred`** | `Deferred` | `_ensure_nonempty_mask` `K==0` guard (unreachable with `K_MULTIPV=8`; trivial 2-line opportunistic cleanup allowed in `HF1-A`). |
| `T-036` | P2 | **`P2-Deferred`** | `Deferred` | `valid_mask=None` docstring/audit deferred; all production callers pass `valid_mask`. |
| `T-037` | P2 | **`P2-Deferred`** | `Deferred` | `_is_sound_sacrifice` excluding `chess.KING` deferred to avoid subtle distribution drift against frozen `cycle_3.pt`. |
| `T-038` | P2 | **`P2-Deferred`** | `Deferred` | `src/train_rl.py` `--device cpu` training flag (production inference unaffected). |
| `T-039` | Confirmed | **`P0`** | `Team HF-1 (HF1-B)` | Atomic `SessionStore.checkout()` refcount, `MAX_SESSIONS_PER_IP=8`, finished-first & no-cross-IP-active eviction, per-IP rate limits (`20/m` new_game, `90/m` move, `60/m` other -> `429`), `async def index()` (`CQ-05`). |
| `T-040` | Confirmed | **`P0`** | `Team HF-1 (HF1-B)` | Re-validate move legality inside `thread_lock`, guard `set_mode`/`resign`/`get_pgn`/`get_session` against active `thread_lock` (`409` or wait), catch `BaseException` on `new_game` opening move (or register after success). |
| `T-041` | Confirmed | **`P0`** | `Team HF-1 (HF1-B)` *(co: `HF1-A`)* | `HF1-B`: snapshot/restore `session.agent.profiler` & mutable counters around `observe+select_move` rollback; `HF1-A`: fix `ragebait_agent.py:569,751-760` initial `opp_rem_s` fallback to `base_time_sec`. |
| `T-042` | Confirmed | **`P0`** | `Team HF-1 (HF1-B)` *(co: `HF2-A` via `T-092`)* | Read `STOCKFISH_POOL_WORKERS` (fallback `STOCKFISH_POOL_SIZE`, default `2`), call `torch.set_num_threads(TORCH_NUM_THREADS=2)` & `set_num_interop_threads(1)` on CPU (`CQ-01`). |
| `T-043` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-B)` | Cache incremental SAN moves for O(N) `_build_pgn()`, add `asyncio.Semaphore(pool_size * 4)` + dedicated `ThreadPoolExecutor`, map `TimeoutError -> 503 Retry-After: 2`, offload lifespan init/close (`CQ-01`). |
| `T-044` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` *(co: `HF2-A` via `T-092`)* | Pure ASGI `32 KB` (`32768 B`) request body size cap middleware (`Content-Length` + streaming `receive()`) -> HTTP `413` (`CQ-05`). |
| `T-045` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` | Set exact HF-iframe-safe CSP (`frame-ancestors 'self' https://huggingface.co https://*.hf.space`, NEVER `X-Frame-Options: DENY`), `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/*` (`CQ-05`). |
| `T-046` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-B)` | Disable `/docs`, `/redoc`, `/openapi.json` by default (`ENABLE_API_DOCS=1` opt-in; `CQ-04`). |
| `T-047` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` | Lock `/api/health` readiness contract: `{status, version, device, cuda, stockfish_ok, model_sha256}`, HTTP `503` on unhealthy pool/components, omit host `weights` path & saturation counts, update `test_server_concurrency.py` (`CQ-04`). |
| `T-048` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-B)` | Allowlist `{loc, msg, type}` in `RequestValidationError` (drop `Exception: str` & input echo); call `logger.exception(...)` in 500 handler. |
| `T-049` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` *(co: `HF1-C`)* | `HF1-B`: issue `session_token` in `/api/new_game` & validate `X-Session-Token` via `hmac.compare_digest` (when supplied or `REQUIRE_SESSION_TOKEN=1`); `HF1-C`: send `X-Session-Token`, export `ragebait_match.pgn` (`CQ-05`). |
| `T-050` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` | Use `dataclasses.replace(session.agent.last_clock_telemetry, ...)` at `server.py:632-640` so live `blunder_streak`/`panic_score`/`z_win`/`cadence_ratio` flow into `ctx[19,23,24,25]` (`CQ-09`). |
| `T-051` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-B)` *(co: `HF1-C`)* | `HF1-B`: server-authoritative clocks via `time.monotonic()`, emergency blitz `observe` skip/downscale, flag `time_forfeit`; `HF1-C`: validate `sessionId` regex & `encodeURIComponent()` (`CQ-05`). |
| `T-052` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` | Reject post-game-over `/api/resign` & `/api/mode` with `400`; reject concurrent `/api/move` on locked session with `409 Conflict`. |
| `T-053` | P2 | **`P2-Deferred`** | `Deferred` | Pydantic `ConfigDict(extra="forbid")` (trivial 2-line opportunistic cleanup allowed in `HF1-B`). |
| `T-054` | P2 | **`P2-Deferred`** | `Deferred` | Remove duplicate root `/` `StaticFiles` mount & generic 404 string (trivial 3-line opportunistic cleanup allowed in `HF1-B`). |
| `T-055` | P2 | **`P2-Deferred`** | `Deferred` | Background 60s reaper & `MAX_GAME_PLIES` deque caps deferred (120s finished-game priority eviction already included in `T-039`). |
| `T-056` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` | Add safe `_env_int`/`_env_float`, read `PORT` (default `7860`) & `HOST` in `main()`, fail fast on explicit missing/non-executable `STOCKFISH_PATH` (`CQ-08`). |
| `T-057` | P2 | **`P2-Deferred`** | `Deferred` | `CUDA_VISIBLE_DEVICES=""` Windows fix & `WEIGHTS_PATH` env override (trivial 2-line opportunistic cleanup allowed in `HF1-B`). |
| `T-058` | Confirmed | **`P0`** | `Team HF-1 (HF1-C)` *(co: `HF1-A`)* | `HF1-C`: fix slot owner inversion (`check_delivered_17`, `checkmate_execution_08`) & POV breaks (`missed_mate_19`, `bn_139`), forbid `"your {piece}"` in bot triggers; `HF1-A`: guard `opening_shame` on `ply <= 8 and self.last_opp_move_san` (`CQ-03`). |
| `T-059` | Confirmed | **`P0`** | `Team HF-1 (HF1-C)` | Expand frequent triggers `>=40` lines, LRU within same trigger for high-priority triggers (never leak generic fallback), restrict clock-tell fallback to `(clock_tell, "any")` only (`CQ-03`). |
| `T-060` | Confirmed | **`P0`** | `Team HF-1 (HF1-C)` | Strip `mined_receipts.mined_snippets` (slurs/profanity), replace `bn_009` (`"Brick check"`), generalize `_validate_guardrails` to block all illegal-move memes & slurs/self-harm (`CQ-03`). |
| `T-061` | Downgraded -> P1 | **`P1`** | `Team HF-1 (HF1-C)` | Overhaul all 172 flagged AI-slop/polite golf-announcer lines in `humiliation_corpus.json` per Team 03 blueprints reconciled with `CQ-03` Fog-of-War slot policy; replace polite fallback at `banter.py:382`. |
| `T-062` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Eliminate `"on/via {move_san}"`, `"down {eval_pawns}"`, `{think_sec} seconds` -> `{think_sec}s`; skip templates requiring missing/defaulted `{piece}`/`{square}`/`{move_san}` (`CQ-03`). |
| `T-063` | Confirmed | **`P1`** | `Team HF-1 (HF1-C)` *(co: `HF1-A`, `HF1-B`)* | Add `resignation`, `quiet_move_taunt`, `underpromotion_bm`, `multi_queen_bm`, `clock_panic`, `opening_blunder`; `HF1-A`: map all 4 promos & emit `serious_mode_activated` ONCE only when `mode=="serious"`; `HF1-B`: wire `/api/resign` banter; **KEEP 85-95% rate** (`CQ-03`). |
| `T-064` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Clean `data/transcript_corpus.json`: remove/rewrite 22 hardcoded board/clock/stalemate lies & self-owns, fix `"Comback"`, pull `mittens_psyop` out of `_GENERIC_FALLBACK_TRIGGERS` (`CQ-03`). |
| `T-065` | P2 | **`P2-Deferred`** | `Deferred` | `mate_threat -> check_delivered` alias (trivial 1-line opportunistic fix in `HF1-C`); tier-merge & opener 2-gram ring buffer deferred. |
| `T-066` | P2 | **`P2-Deferred`** | `Deferred` | `_clean_slot_value` float string clamp & unconditional lock (trivial 3-line opportunistic fix in `HF1-C`). |
| `T-067` | Confirmed | **`P0`** | `Team HF-1 (HF1-B)` *(co: `HF1-C`)* | `HF1-B`: strip all live telemetry from `_session_snapshot` when `game_over=False`, emit `player_blunder` bool, add `GET /api/autopsy/{sid}`; `HF1-C`: consume `player_blunder` & fetch `/api/autopsy/{sid}` only on `Ctrl+Shift+D` (`CQ-02`). |
| `T-068` | Confirmed | **`P0`** | `Team HF-1 (HF1-C)` | Ban `{cpl_loss}`, `"centipawns"`, `{eval_pawns}`, `{inferred_tier}` in live `banter.text` (`CQ-03`); harden sanitizer regex in `src/banter.py:25` and `web/app.js:224-231`. |
| `T-069` | Confirmed | **`P0`** | `Team HF-1 (HF1-B)` *(co: `HF1-C`)* | `HF1-B`: decouple live `serious_mode` (`session.mode == "serious"`) and non-leaky `bot_mood` from hidden `shark_lock`, expose `shark_lock_triggered`/`shark_lock_ply` in Autopsy only; `HF1-C`: drive `#serious-pill` strictly from `state.mode === "serious"` (`CQ-02`). |
| `T-070` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Implement `clearAutopsyDOM()` on drawer close & `startNewGame()`, refresh if open after fetch, reset `state.autopsyEvalVisible = true` on New Game & game-over (`CQ-02`). |
| `T-071` | Confirmed | **`P1`** | `Team HF-1 (HF1-B)` *(co: `HF1-C`)* | `HF1-B`: seed `[0]` on Black `new_game`, record post-human & terminal checkmate/draw evals + `blunder_plies`; `HF1-C`: plot crimson blunder dots only for clamped human-adverse swings / `blunder_plies` (`CQ-02`). |
| `T-072` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-B)` *(co: `HF1-C`)* | `HF1-B`: persist `tell_timeline` & `cadence_log` on `GameSession`, return fresh resignation banter + full autopsy from `/api/resign`; `HF1-C`: render chronological timeline & server cadence log (`CQ-02`). |
| `T-073` | P2 | **`P2-Deferred`** | `Deferred` | Autopsy in-drawer New Game/PGN buttons & scroll lock deferred (`Escape` priority over `#promo-modal` is trivial alongside `T-079`). |
| `T-074` | P2 | **`P2-Deferred`** | `Deferred` | Largest-remainder 100% rounding, mood display labels, `min-width: 6px` sliver & Autopsy scroll cue deferred (`map_tier: "Uncertain"` uniform prior handled in `CQ-02`). |
| `T-075` | Confirmed | **`P1`** | `Team HF-1 (HF1-C)` | Exponential-backoff retry (5x) with `"Waking engine..."` toast in `startNewGame()`, plus HTTP `404` session expiry auto-recovery across move/resign/mode. |
| `T-076` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Add `state.resigning` guard/button disable on `#resign-btn` and reconcile `#mode-select` via `POST /api/mode` after in-flight `/api/new_game`. |
| `T-077` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Sync `state.pgn` without async fetch before `copyTextSafe()`, add iOS selection calls, render fallback selectable `<textarea>` on iframe clipboard block. |
| `T-078` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Persist `VillainSFX` mute state in `localStorage` (`try/catch`) and sync `#sound-btn` label in `init()`. |
| `T-079` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Suppress `ArrowLeft`/`ArrowRight`/`Home`/`End` ply scrubbing and `Ctrl+Shift+D` while `#promo-modal` or `#autopsy-drawer` is open. |
| `T-080` | P2 | **`P2-Deferred`** | `Deferred` | Lock board during promo modal, clear `#banter-text` on New Game, defer `revokeObjectURL` 1000ms. |
| `T-081` | P2 | **`P2-Deferred`** | `Deferred` | `VillainSFX` `DynamicsCompressorNode` & async `ctx.resume().then(...)` envelope scheduling. |
| `T-082` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Fix Eval Sparkline SVG: `gradientUnits="userSpaceOnUse"`, remove `preserveAspectRatio="none"` distortion, WCAG AA `10px` `#94a3b8` Y-axis labels, add X-axis ply ticks. |
| `T-083` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Clip Villain SVG Avatar with `<clipPath id="avatarClip"><circle cx="60" cy="60" r="52"/></clipPath>`, pull crown tips inward, set `.avatar-shell { overflow: hidden; }`. |
| `T-084` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Override Obsidian board coordinate contrast (`#0f172a`/`#f1f5f9`, `11px` bold) and `body[data-board-theme="obsidian"] cg-board square.move-dest:hover` inside `web/styles.css` (do not edit vendor CSS). |
| `T-085` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Add `color-scheme: dark;` on `:root` and high-contrast `:focus-visible` outline (`var(--accent)`) in `web/styles.css`. |
| `T-086` | P2 | **`P2-Deferred`** | `Deferred` | Muted text WCAG AA `#8da0b8` & dark captured pieces / `.dot-black` polish. |
| `T-087` | P2 | **`P2-Deferred`** | `Deferred` | Desktop `1440x900` board scaling & `1280x800` topbar wrap polish. |
| `T-088` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Fix mobile (`<=640px`) 4-row topbar wrap pushing `#banter-text` below fold: collapse secondary topbar controls into compact menu (`<=56px` bar) or reorder `.villain-card` above board. |
| `T-089` | Uncontested P1 | **`P1`** | `Team HF-1 (HF1-C)` | Enforce `>=44x44px` mobile touch targets across topbar, board-toolbar, move-history scrub/plies, and `#close-autopsy-btn` (`@media (max-width: 640px)`). |
| `T-090` | P2 | **`P2-Deferred`** | `Deferred` | `.autopsy-panel` `height: 100dvh` (trivial 1-line opportunistic cleanup allowed in `HF1-C`). |
| `T-091` | Confirmed | **`P0`** | `Team HF-2 (HF2-A)` | Prepend HF Spaces YAML frontmatter (`sdk: docker`, `app_port: 7860`, `title`, `emoji`, `colorFrom`, `colorTo`, `pinned`) to `README.md` (`CQ-08`). |
| `T-092` | Confirmed | **`P0`** | `Team HF-2 (HF2-A)` | Align `Dockerfile` & `docker-compose.yml` to port `7860`, `127.0.0.1` healthcheck, `--proxy-headers --forwarded-allow-ips='*' --limit-concurrency 128 --timeout-graceful-shutdown 6`, 2-vCPU env vars, `read_only: true`, `tmpfs: [/tmp]`, `cpus: "2.0"` (`CQ-01`, `CQ-08`). |
| `T-093` | Confirmed | **`P0`** | `Team HF-2 (HF2-A)` | Run `useradd -m -u 1000 user` before `COPY`, set `HOME`/`XDG_CACHE_HOME`/`TORCH_HOME`/`TMPDIR` to writable paths, `COPY --chown=1000:1000`, `USER 1000` (`CQ-08`). |
| `T-094` | Confirmed | **`P1`** | `Team HF-2 (HF2-A)` | Author minimal CPU-only `requirements-hf.txt` (`chess>=1.11.2`, no `pytest`/`httpx`/`cu126`), wire into `Dockerfile`, update `requirements.txt:7` to `chess>=1.11.2` (`CQ-08`). |
| `T-095` | Confirmed | **`P1`** | `Team HF-1 (HF1-A)` *(co: `HF2-A` via `T-092`)* | `HF1-A`: shared cross-platform `resolve_stockfish_path()` in `src/config.py` (used by `uci_pool.py`, `ragebait_uci.py`, `arena.py`, `server.py`); `HF2-A`: add `/usr/games` to `ENV PATH` in `Dockerfile` (`CQ-08`). |
| `T-096` | Uncontested P1 | **`P1`** | `Team HF-2 (HF2-A)` | Pin `python:3.12-slim-bookworm`, replace `curl` with Python `urllib` healthcheck (`--start-period=30s`), add build-time `uciok` check, least-volatile `COPY` order, exclude `elo_tilt_stats.json`, harden `.dockerignore` (`CQ-08`). |
| `T-097` | Uncontested P1 | **`P1`** | `Team HF-2 (HF2-A)` | Author `HOSTING_HF.md` (HF Docker SDK deploy, Protected/Private Space visibility, `HF_TOKEN` hygiene, staging-to-prod workflow) and link from `HOSTING.md`. |
| `T-098` | Confirmed | **`P1`** | `Team HF-2 (HF2-B)` | Build `scripts/prep_hf_deploy.ps1` staging ONLY clean allowlisted `~2.3 MB` runtime bundle with strict `<10 MB` gate, `cycle_3.pt` SHA-256 check, zero `bin/stockfish.exe` or unused `.pt` (`CQ-08`). |
| `T-099` | Confirmed | **`P1`** | `Team HF-2 (HF2-B)` *(co: `HF2-A`)* | `HF2-B`: enforce non-LFS clean staging in `scripts/prep_hf_deploy.ps1` asserting zero dev/swarm files and zero `c:\Users\` strings in staged bundle (no `.gitattributes` LFS); `HF2-A`: add `*.log`, `*.pyo`, `.env*`, `dist/` to `.gitignore` (`CQ-08`). |

---

## 5. Verification Checksum for `@triage-workpack-planner`

- **Raw Tickets**: `145` (`31 P0 | 73 P1 | 41 P2`) across 20 critic reports -> **Deduplicated**: `99` (`T-001..T-099`).
- **Binding Severities**: `27 P0 + 51 P1 + 20 P2-Deferred + 1 Rejected/FalsePos (T-015) = 99`.
- **Scheduled Primary Counts (`P0 + P1 = 78`)**:
  - `HF1-A`: `14 P0 + 17 P1 = 31`
  - `HF1-B`: `6 P0 + 13 P1 = 19`
  - `HF1-C`: `4 P0 + 16 P1 = 20`
  - `HF2-A`: `3 P0 + 3 P1 = 6`
  - `HF2-B`: `0 P0 + 2 P1 = 2`
  - **Total Scheduled**: `31 + 19 + 20 + 6 + 2 = 78` (`100%` of Binding P0 + P1; `0` orphaned; `0` overlapping files).
- **HF2-C (`@hf2-shipgate-qa`)**: Runs final verification after Team HF-1 + HF2-A/B land (`python -m pytest -q` = `0 failed, 0 skipped`, live CPU server port `7860`, `/api/health` 200/503, Fog-of-War Playwright check, desktop/mobile PNGs, `prep_hf_deploy.ps1` `<10 MB` staging check, `0` leftover `stockfish.exe`).
