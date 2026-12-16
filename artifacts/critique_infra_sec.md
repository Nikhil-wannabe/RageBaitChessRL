# Phase 1B Adversarial Audit — Cloud Hosting, Concurrency & Security (`@critic-infra-sec`)

- **Target Repo**: `c:\Users\nkris\Downloads\RageBaitChessRL`
- **Status**: **APPROVED (0 P0, 0 P1 remaining — all 4 P1 findings patched by `@prog-host-backend` and empirically re-verified)**
- **Audited Files**: `server.py`, `Dockerfile`, `docker-compose.yml`, `HOSTING.md`, `requirements.txt`, `tests/test_server_concurrency.py`, plus cross-checks against `src/ragebait_agent.py`, `src/banter.py`, `src/probe_book.py`, `src/cadence.py`, `src/uci_pool.py`, `web/*.js`, `web/*.html`.

---

## Executive Summary

**FINAL VERDICT: APPROVED.** All 4 P1 findings raised in initial audit (#31) have been patched by `@prog-host-backend` (#33) and re-verified against live endpoints and `tests/test_server_concurrency.py` (**4/4 PASSED** in 14.99s, **0 new `stockfish.exe` zombies**).

Baseline `python -m pytest tests/test_server_concurrency.py -v` passes **4/4** in 14.99s with **0 new `stockfish.exe` zombie processes** (pre-existing external PID `10088` unchanged), and live `/api/move` returns valid v1.1 fields (`bot_mood`, `opening_name`, `bm_promotions_done`, `traps_sprung`, `banter`, `banter_debug`, `eval_history`, `captured`). `web/` contains zero unsafe HTML sinks (`innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval(`).

---

## Findings

### P0 — Critical Blockers
None. (Shared PyTorch weights are frozen/eval-only; `StockfishPool` release is guarded in `with pool.acquire()` + `try/finally: session.agent.engine = None`; `lifespan` shuts down all spawned workers cleanly with 0 zombies; unhandled 500s do not leak tracebacks; static path traversal returns 404.)

---

### P1 — Must Fix Before Sign-Off (`@prog-host-backend`)

#### P1-1. Concurrency Data Race on Client Disconnect + Permanent Session Bricking on Mid-Turn Error (`server.py:240-269, 521-662`)
- **Defect A (Disconnect race)**: `new_game` and `make_move` hold `asyncio.Lock` (`session.lock`) around `await asyncio.to_thread(...)`. If the client disconnects mid-move (`CancelledError`), `async with session.lock:` releases `session.lock` immediately while the background worker thread is still mutating `session.board`, `session.agent.engine`, `session.agent.profiler`, and `session.move_history`. A second request for the same `session_id` can concurrently run on the same `GameSession`, and `SessionStore` checks only `sess.lock.locked()`, allowing premature eviction while a worker thread is active.
- **Defect B (Mid-turn state corruption — empirically reproduced)**: `_run_human_and_bot_turn` calls `_record_capture()` before `observe_opponent_move()`, and calls `session.board.push(human_move)` + `session.move_history.append(...)` before `session.agent.select_move(...)`.
  - **Receipt**: Injecting a transient `RuntimeError` in `select_move` produced `fail=500`, followed by `retry=400 {"detail":"Not human's turn"}` with `board.turn == False` — the session is permanently bricked.
  - Similarly, `new_game(human_color="black")` adds `session` to `state.store` before `_run_bot_opening_move`, leaving a half-initialized session stored if opening move fails.
- **Required Fix**:
  1. Add `thread_lock: threading.Lock = field(default_factory=threading.Lock)` to `GameSession`. Acquire `with session.thread_lock:` inside `_run_bot_opening_move` and `_run_human_and_bot_turn`, and guard eviction in `SessionStore._evict_expired_locked` / `SessionStore.add` with `(not sess.lock.locked()) and (not sess.thread_lock.locked())`.
  2. Make `_run_human_and_bot_turn` atomic: run `observe_opponent_move` and `select_move` on `board_after_human = board_before.copy(stack=True); board_after_human.push(human_move)` BEFORE mutating `session.board`, `session.captured_*`, and `session.move_history` (commit human move + bot decision only after both succeed).
  3. In `new_game`, remove `session` from `state.store` in an `except:` block if `_run_bot_opening_move` raises.

#### P1-2. `#22` Shared Read-Only Components (`banter_engine`, `probe_book`, `cadence`) Not Wired in `AppState` (`server.py:286-312, 412-449`)
- **Defect (empirically reproduced)**: Probe showed:
  `SHARING: {'policy_net': True, 'value_net': True, 'banter_engine': False, 'probe_book': False, 'cadence': False, 'profiler_isolated': True, 'recent_ids_isolated': True, 'board_isolated': True, 'engine_cleared': True}`.
- Because `_create_session_agent()` omits `banter_engine`, `probe_book`, and `cadence`, every `POST /api/new_game` synchronously reads and JSON-parses `data/transcript_corpus.json` (157 KB) + `data/humiliation_corpus.json` (99 KB) and builds a new `ProbeBook` on the FastAPI event loop, duplicating 506 banter entries × 64 sessions in memory.
- Verified safe to share: `BanterEngine.select_banter()` takes per-session `recent_ids=self._banter_recent_ids` (and `reset_game()` only clears `self._banter_recent_ids`); `ProbeBook` is immutable after init; `CadenceController` is stateless (`__dict__ == {}`).
- **Required Fix**: Instantiate `state.banter_engine = BanterEngine()`, `state.probe_book = ProbeBook()`, and `state.cadence = CadenceController()` once in `lifespan()` (clear on shutdown), and pass all three into `RageBaitAgent(...)` in `_create_session_agent()`.

#### P1-3. Missing `X-Content-Type-Options: nosniff` Header & Incomplete Input Validation (`server.py:451-495, 705-719`)
- **Defect A (Missing header — empirically reproduced)**: `HEALTH nosniff: None`; `PGN headers: {'content-length': '176', 'content-type': 'text/plain; charset=utf-8'}` — no `X-Content-Type-Options: nosniff` anywhere in `server.py`.
- **Defect B (Validation gaps — empirically reproduced)**:
  - `POST /api/move` with `session_id="<script>alert(1)</script>"` bypassed Pydantic validation (returned 404 instead of 422).
  - `GET /api/pgn/{session_id}` and `GET /api/session/{session_id}` do not validate path `session_id` format/length.
  - `POST /api/mode` with mismatched `session_id` and `game_id` silently accepted (`200`) and ignored `game_id`.
  - `POST /api/move` with JSON `{"human_clock_sec": NaN}` returned `500 Internal server error` instead of `422`.
- **Required Fix**:
  1. Add an HTTP middleware setting `response.headers.setdefault("X-Content-Type-Options", "nosniff")` on all responses, and explicitly set `media_type="text/plain; charset=utf-8"` + `headers={"X-Content-Type-Options": "nosniff"}` on `/api/pgn/{session_id}`.
  2. Restrict `session_id` / `game_id` in `_SessionRefMixin` to `pattern="^[A-Za-z0-9_-]{1,64}$"` (keeps `404` for valid-format unknown IDs like `"nonexistent"`), validate mismatch (`if self.session_id and self.game_id and self.session_id != self.game_id: raise ValueError(...)`), and apply `FastAPI Path(..., min_length=1, max_length=64, pattern="^[A-Za-z0-9_-]{1,64}$")` to `/api/pgn/{session_id}` and `/api/session/{session_id}`.
  3. Set `allow_inf_nan=False` on float fields (or `model_config = ConfigDict(allow_inf_nan=False)`) in `NewGameRequest` and `MoveRequest` so `NaN`/`Infinity` return `422`.

#### P1-4. Linux Stockfish Binary Fallback Bug & Cloud PaaS / Docker Readiness Gaps (`server.py:49-72`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`)
- **Defect A (`server.py:55-62`)**: `resolve_stockfish_path()` checks `PROJECT_ROOT / "bin" / "stockfish.exe"` *before* `/usr/games/stockfish` on all OSes. On Linux/WSL with a checkout containing `bin/stockfish.exe` and no `STOCKFISH_PATH` env var, it selects the Windows `.exe` and crashes with `OSError: Exec format error`.
- **Defect B (`Dockerfile:39-42`)**: Hardcodes `--port 8000` and `http://localhost:8000/api/health`, ignoring dynamic `$PORT` injected by Railway/Render/Cloud Run (contradicting `HOSTING.md`'s Railway `PORT` guidance), and omits `--workers 1` (if `WEB_CONCURRENCY > 1` is set in cloud env, in-memory `SessionStore` breaks).
- **Defect C (Missing `.dockerignore`)**: Docker / Fly / Railway builds upload `bin/stockfish.exe`, unused checkpoints (`init.pt`, `cycle_0..2.pt`), `.git/`, `.pytest_cache/`, `tests/`, `artifacts/`, `research/`, and `scripts/` into build context.
- **Defect D (`docker-compose.yml`)**: Missing `init: true` (zombie subprocess reaper) and `stop_grace_period: 15s`.
- **Required Fix**:
  1. In `resolve_stockfish_path()`, only append `bin/stockfish.exe` when `sys.platform.startswith("win")`; on POSIX check `/usr/games/stockfish`, `/usr/bin/stockfish`, `bin/stockfish`, `shutil.which("stockfish")`.
  2. In `Dockerfile`, add `PORT=8000` to `ENV`, update `HEALTHCHECK` to `CMD sh -c 'curl -fsS http://localhost:${PORT:-8000}/api/health || exit 1'`, and update `CMD` to `["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]`.
  3. Add `.dockerignore` excluding `.git`, `__pycache__`, `*.pyc`, `.pytest_cache`, `bin/`, `tests/`, `artifacts/`, `research/`, `scripts/`, `models/*` with `!models/ragebait_policy_cycle_3.pt`.
  4. Add `init: true` and `stop_grace_period: 15s` in `docker-compose.yml`.

---

### P2 — Advisory / Non-Blocking
1. **`/api/health` worker liveness (`server.py:506, 517`)**: `pool.worker_pids` checks `e.pid is not None`, which stays truthy if a subprocess exits abnormally. Optionally verify `e._proc.poll() is None` across `pool._engines` when reporting `stockfish_ok`.
2. **Stale banter on silent turns (`server.py:394-396`)**: Retaining prior `session.banter` when a turn emits `None` can cause clients to see repeated banter unless deduplicated. Keep as-is only if `web/app.js` relies on sticky banter; otherwise clear or document.
3. **Regression tests (`tests/test_server_concurrency.py`)**: Add assertions for v1.1 fields (`bot_mood`, `opening_name`, `banter`, `banter_debug`), shared `banter_engine`/`probe_book`/`cadence` with isolated per-session `_banter_recent_ids`/`profiler`, `X-Content-Type-Options: nosniff`, invalid `session_id`/`NaN` returning `422`, mid-turn failure rollback, and `SESSION_TTL_SEC` eviction.

---

## Initial Verification Receipts (Pre-Patch)

- **Pytest**: `python -m pytest tests/test_server_concurrency.py -v` -> **3 passed in 10.90s**.
- **Stockfish processes**: Before `[10088]`, After `[10088]`, **NEW zombies = `set()` (0)**.
- **v1.1 Live `/api/move` sample**:
  - `bot_mood='mocking'`, `opening_name="King's Pawn Game"`, `bm_promotions_done=0`, `traps_sprung=0`
  - `banter={'text': 'e4? That opening belongs in a museum of bad habits.', 'mood': 'mocking'}`
  - `banter_debug={'trigger': 'opening_shame', 'line_id': 'opening_shame_01', 'pillar': 'Opening Shaming', ...}`
  - `eval_history=[0, 36]`, `captured={'white': [], 'black': [], 'material_diff': 0}`
- **Same-session concurrent `/api/move` + non-blocking `/api/health`**: `[200, 400]`, `/api/health` returned `200` in **3.6 ms**.
- **TTL eviction**: `SESSION_TTL_SEC=1.5` -> after 1.7s, `evict_expired()` evicted **4/4** sessions, subsequent `GET /api/session/{id}` returned `404`.
- **500 traceback leak check**: Forced `RuntimeError("SECRET_LEAK_TOKEN_999")` -> `500 {"detail":"Internal server error"}`, `leaked=False`.
- **Docker dependency check**: Third-party imports across `server.py` + `src/*.py` = `['chess', 'fastapi', 'numpy', 'pydantic', 'torch', 'uvicorn']`, all installed in `Dockerfile` (CPU PyTorch `2.14.1` first, no `requirements.txt` CUDA overwrite).
- **Web XSS check**: Zero matches for `innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(` in `web/*.js`, `web/*.html`.

---

## Re-Verification Receipts (Post-Patch `#33` — ALL P1s RESOLVED)

- **Pytest**: `python -m pytest tests/test_server_concurrency.py -v` -> **4 passed in 14.99s** (`test_health_and_weights_sha256`, `test_four_concurrent_sessions_isolated`, `test_errors_mode_resign_pgn_and_eviction`, `test_v11_fields_shared_components_security_rollback_and_ttl`).
- **P1-1 Verified (Disconnect lock + atomic rollback)**:
  - `GameSession.thread_lock` present (`HAS thread_lock: True`), acquired in `_run_bot_opening_move` & `_run_human_and_bot_turn`, checked alongside `lock.locked()` in `SessionStore._evict_expired_locked` & `SessionStore.add`.
  - Mid-turn `select_move` failure rollback: `MID-TURN ROLLBACK: fail=500 retry=200 moves=2` (session no longer bricked).
  - `new_game(human_color="black")` opening-move failure rollback: `NEW_GAME BLACK ROLLBACK: status=500 store_delta=0`.
- **P1-2 Verified (`#22` shared read-only components)**:
  - `SHARING: {'policy_net': True, 'value_net': True, 'banter_engine': True, 'probe_book': True, 'cadence': True, 'profiler_isolated': True, 'recent_ids_isolated': True, 'board_isolated': True}`.
- **P1-3 Verified (`X-Content-Type-Options: nosniff` + strict validation)**:
  - `/api/health`: `200`, `x-content-type-options: nosniff`, `stockfish_ok: True`.
  - `/api/pgn/{id}`: `200`, `content-type: text/plain; charset=utf-8`, `x-content-type-options: nosniff`.
  - Validation probe: `xss_post=422`, `xss_session=422`, `unknown_valid=404`, `mismatch_ids=422`, `nan_clock=422`, `inf_tc=422`.
- **P1-4 Verified (Linux Stockfish + Docker/Cloud readiness)**:
  - `resolve_stockfish_path()` guards `bin/stockfish.exe` behind `sys.platform.startswith("win")`.
  - `Dockerfile` sets `PORT=8000`, dynamic `${PORT:-8000}` in `HEALTHCHECK` and `CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]`.
  - `docker-compose.yml` adds `init: true` and `stop_grace_period: 15s`.
  - `.dockerignore` excludes `.git/`, `__pycache__/`, `.pytest_cache/`, `bin/`, `tests/`, `artifacts/`, `research/`, `scripts/`, and non-production checkpoints while keeping `!models/ragebait_policy_cycle_3.pt`.
- **Live v1.1 `/api/move` & Zero Zombies**:
  - `MOVE v1.1: 200` (`bot_mood='predator'`, `opening_name="King's Pawn Game"`, `bm_promotions_done=0`, `banter={'text': 'Putting your pieces on autopilot with e4 is exactly how I like my prey.', 'mood': 'predator'}`, `eval_history=[0, 36]`, `captured={'white': [], 'black': [], 'material_diff': 0}`).
  - Stockfish processes before/after: `[10088]` -> `[10088]`, **NEW zombies = `set()` (0)**.

**SIGN-OFF: APPROVED (`@critic-infra-sec`)**
