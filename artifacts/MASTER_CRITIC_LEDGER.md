# RageBaitChessRL — Master Critic Ledger (`MASTER_CRITIC_LEDGER.md`)

- **Author**: `@triage-workpack-planner` (Triage Council)
- **Sources**: `artifacts/triage/01_dedup_inventory.md`, `artifacts/triage/02_repro_receipts.md`, `artifacts/triage/03_arbitration.md`, and `artifacts/critics/team03_roast_comedian.md`
- **Status**: **BINDING EXECUTION CONTRACT** for Team HF-1 (`HF1-A/B/C`) & Team HF-2 (`HF2-A/B/C`)

---

## 1. Executive Tally

| Metric | Count | Breakdown / Notes |
|---|---:|---|
| **Total Critic Reports** | **20** | Teams 01–10 (2 reports/team, Waves 1A–1C complete) |
| **Total Raw Critic Tickets** | **145** | `31 P0` \| `73 P1` \| `41 P2` (`0` orphaned raw IDs) |
| **Deduplicated Canonical Tickets** | **99** | `T-001..T-099` (`46` duplicate/overlapping raw tickets merged) |
| **Confirmed Binding `P0`** | **27** | All 27 scheduled (`HF1-A: 14`, `HF1-B: 6`, `HF1-C: 4`, `HF2-A: 3`, `HF2-B: 0`) |
| **Confirmed Binding `P1`** | **51** | All 51 scheduled (`HF1-A: 17`, `HF1-B: 13`, `HF1-C: 16`, `HF2-A: 3`, `HF2-B: 2`; includes `T-061` downgraded P0 -> Binding P1) |
| **P2-Deferred** | **20** | Cleanly deferred post-HF (see §5) |
| **FalsePos / Rejected** | **1** | `T-015` (intentional Section 5.3 monotone safety floor, verified by `tests/test_policy.py:389` & `tests/test_uci_pool.py:147`) |
| **Total Scheduled (`P0 + P1`)** | **78** | **100% of Binding P0+P1 scheduled** (`0` orphaned, `0` file overlaps) |

---

## 2. Shared Cross-Team Contracts

### 2.1 Exact API JSON Contract (`server.py` <-> `web/app.js`)

1. **Live Match Responses (`game_over == False` and `include_autopsy == False`)** — returned by `POST /api/new_game`, `POST /api/move`, `POST /api/mode`, `GET /api/session/{session_id}`:
   - **INCLUDED (Fog-Safe Fields ONLY)**:
     - `session_id`, `game_id`, `session_token` (issued on `/api/new_game`)
     - `fen`, `legal_dests`, `human_color`, `mode` (`"ragebait" | "serious"`)
     - `serious_mode`: `bool(session.mode == "serious")` ONLY while live (NEVER exposes internal `shark_lock`)
     - `bot_mood`: when `session.mode == "serious"`, `"serious"`; when `session.mode == "ragebait"`, map any internal `"serious"` mood to `"predator"`. Allowed set: `("smug", "scheming", "mocking", "predator", "serious", "sadistic_bm")`.
     - `opening_name`
     - `cadence_delay_sec` and `bot_delay_sec` (identical float clamped `[0.0, 4.5]`)
     - `player_blunder`: `bool` (server-computed `True` iff human's last move suffered `>= 150 cp` clamped adverse swing)
     - `banter`: `{"text": str, "mood": str, "ply": int}` or `None` (Fog-of-War sanitized, using Fog-safe `mood`)
     - `captured`: `{"white": [...], "black": [...], "material_diff": int}`
     - `bot_move_uci`, `bot_move_san`, `human_move_san`
     - `human_clock_sec`, `bot_clock_sec` (server-authoritative)
     - `pgn` (O(N) cached PGN string)
     - `move_history`: list of `{"ply": int, "side": "human"|"bot", "uci": str, "san": str}` (**NO `eval_cp` key while live**)
     - `game_over` (`False`), `result` (`"*"`), `termination` (`None`)
   - **STRICTLY OMITTED (absent keys, NOT `null`) while live**:
     - `eval_cp`, `eval_history`, `belief`, `map_tier`, `clock_regime`, `clock_tell`, `traps_sprung`, `bm_promotions_done`, `banter_debug`, `shark_lock_triggered`, `shark_lock_ply`, `internal_serious_mode`, `tell_timeline`, `cadence_log`, `blunder_plies`, `move_history[*].eval_cp`.

2. **Full Autopsy Payload (`_session_snapshot(session, include_autopsy=True)`)** — returned automatically when `game_over == True` (on `/api/move`, `/api/resign`, `/api/session/{id}`) AND on-demand via **`GET /api/autopsy/{session_id}`** (`Ctrl+Shift+D` ONLY):
   - Includes all live fields PLUS:
     - `eval_cp`: `int` (white-perspective cp; includes terminal `±10990` on checkmate and `0` on draw)
     - `eval_history`: `list[int]` (seeded with `[0]` at ply 0 including Black `new_game`, recording every human & bot ply + terminal eval)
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

3. **`POST /api/resign`**:
   - Returns HTTP `400` if already `session.resigned or session.board.is_game_over()`.
   - Emits fresh `resignation` banter, updates `session.banter`/`banter_debug`/`bot_mood`, and returns `_session_snapshot(session, include_autopsy=True)`.

4. **`GET /api/health` Readiness Contract**:
   - Returns HTTP `200` with `Cache-Control: no-store` and exact JSON:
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
   - Returns HTTP **`503`** (`status: "degraded"`) if `stockfish_ok` (`len(pool.worker_pids) == state.pool_size` via `is_alive`) is `False` or any required component (`policy_net`, `banter_engine`, `probe_book`, `cadence`) is uninitialized.
   - **OMIT** `weights`, `active_sessions`, `max_sessions`, `engine_pool_size`.

5. **Security / Header / Session Token Contract**:
   - Pure ASGI `32768`-byte (`32 KB`) body limit -> HTTP `413`.
   - Headers on all responses: `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()`, HF-safe `Content-Security-Policy` (`frame-ancestors 'self' https://huggingface.co https://*.hf.space`; NEVER `X-Frame-Options: DENY/SAMEORIGIN`), plus `Cache-Control: no-store` on `/api/*`.
   - `X-Session-Token` validated via `hmac.compare_digest` when supplied (`403` on mismatch) or strictly when `REQUIRE_SESSION_TOKEN=1`; `web/app.js` sends `X-Session-Token`, validates `sessionId` against `/^[A-Za-z0-9_-]{1,64}$/`, uses `encodeURIComponent()`, and downloads PGN as `ragebait_match.pgn`.

### 2.2 Environment Variable Contract

| Env Var | Canonical Default | Owner(s) | Purpose |
|---|---|---|---|
| `PORT` | `7860` | `HF1-B`, `HF2-A` | Server listen port (`README.md` `app_port: 7860`, `Dockerfile`, `docker-compose.yml`, `server.py` `main()`) |
| `HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | `HF1-B`, `HF2-A` | Bind host in `server.py` `main()` |
| `STOCKFISH_PATH` | Auto-resolved (`resolve_stockfish_path()`) | `HF1-A`, `HF1-B`, `HF2-A` | Fail-fast if explicitly set & missing/non-executable; `/usr/games` on Docker `PATH` |
| `STOCKFISH_POOL_WORKERS` | `2` (fallback `STOCKFISH_POOL_SIZE`) | `HF1-B`, `HF2-A` | 2 workers x 1 thread on 2-vCPU HF Spaces |
| `TORCH_NUM_THREADS` | `2` (`OMP/MKL/OPENBLAS=2`, interop `1`) | `HF1-B`, `HF2-A` | Prevents 8-thread CPU oversubscription |
| `MAX_SESSIONS` / `MAX_SESSIONS_PER_IP` | `64` / `8` | `HF1-B` | Global & per-IP session caps |
| `RATE_LIMIT_NEW_GAME_PER_MIN` / `_MOVE_` | `20` / `90` (`60` other) | `HF1-B` | Per-IP sliding-window rate limits -> `429 Retry-After` |
| `EXPECTED_WEIGHTS_SHA256` | unset (opt-in) | `HF1-B` | Optional startup SHA-256 verification |
| `ENABLE_API_DOCS` / `REQUIRE_SESSION_TOKEN` | `0` / `0` | `HF1-B` | Opt-in `/docs` & strict token enforcement |

### 2.3 `cycle_3.pt` Zero-Shape-Change Invariant

- `models/ragebait_policy_cycle_3.pt` (`297,857` actor params, `87,010` critic params, `D_GLOBAL=32, D_CAND=24, D_IN=56, K_MULTIPV=8`, `1,563,945` bytes, SHA-256 `DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962`) **MUST NOT be modified, re-exported, or shape-altered**.
- Must load with `strict=True` and `weights_only=True` and preserve 100% logit/argmax parity on valid finite inputs.

---

## 3. Strict Non-Overlapping Workpacks

### 3.1 Workpack HF1-A (`@hf1-engine-cpu-fix`)

- **Exclusive Owned Files (11)**:
  `src/config.py`, `src/uci_pool.py`, `src/bayesian_profiler.py`, `src/cadence.py`, `src/probe_book.py`, `src/policy_net.py`, `src/features.py`, `src/ragebait_agent.py`, `tests/test_bm_and_banter.py`, `tests/test_policy.py`, `tests/test_uci_pool.py`.
- **Assigned Tickets (31 Primary + 3 Co-Slices)**:

| Ticket | Sev | Surgical Fix | Explicit Acceptance Test |
|---|---|---|---|
| `T-001` | P0 | `uci_pool.py`: parse `upperbound`/`lowerbound` in `_parse_info_line`; track highest complete exact depth per `(depth, rank)` in `analyze_multipv`; lock `multipv=1` to `bestmove_uci`. | `test_uci_pool.py`: MultiPV=8 returns uniform exact-depth unique moves; MultiPV=1 matches `bestmove_uci`. |
| `T-002` | P0 | `uci_pool.py`: guard `board.is_valid()`, set `self._closed=True` on EOF in `_readline()`, gate `StockfishEngine.pid` & `worker_pids` on `is_alive`, respawn dead worker in `acquire()`. | `test_uci_pool.py`: invalid FEN raises `ValueError` without killing pool; killed worker respawns cleanly on `acquire()`. |
| `T-003` | P0 | `uci_pool.py`: enforce `startup_timeout_s=10.0`/`command_timeout_s=15.0` in `_readline()` + `acquire(timeout=12.0)` -> `TimeoutError`, decouple `_close_lock`, always reap if `poll() is None`, parallel `pool.close()` `<=3s`, bounded 4 KB stderr tail. | `test_uci_pool.py`: `close()` while searching finishes `<3s` with `0` orphan processes; blocked `acquire()` raises `TimeoutError`. |
| `T-004` | P1 | `uci_pool.py`: use private `_UNSET = object()` sentinel default for `nodes` in `analyze_multipv`. | `test_uci_pool.py`: explicit `nodes=24000` with `movetime_ms` preserves `nodes=24000` cap. |
| `T-005` | P0 | `ragebait_agent.py` + `config.py`: skip live PC when `agent_rem_s < 30.0`, cap live PC to `<=3` cands (`4000`/`2500` nodes, `<=400ms` deadline); pre-empt MultiPV=8 at `HMC >= 70`; cap anti-draw at `min(400, max(150, mt_ms//3))`. | `test_uci_pool.py`: live PC at `20s` clock is skipped; at `120s` finishes `<=400ms`; `HMC=72` skips MultiPV=8. |
| `T-006` | P1 | `ragebait_agent.py`: derive `agent_rem_s` from `eff_clock`; assign untimed live budgets (`350ms` root MultiPV=8, `depth=18, movetime_ms=800` Serious/Shark). | `test_uci_pool.py`: untimed `live_mode=True` Serious Mode uses `depth=18, movetime_ms=800`. |
| `T-007` | P1 | `ragebait_agent.py`: clamp `wac_depth <= 18`, default `movetime_ms=2500` when no `nodes_override`/`depth_override`, short-circuit return before state mutation/tensors. | `test_uci_pool.py`: `is_wac=True` leaves `_bot_moves_made` & `last_decision` untouched. |
| `T-008` | P0 | `ragebait_agent.py`: split `hard_draw` vs `soft_rep2`; enforce decisive/mate-preservation bounds on `soft_rep2` (`>=500` or mate if `v1>=MATE`, `>=300` if `v1>=500`, `>=max(150, v1-max(100, delta_max))` if `150..499`) and `score_cp > 0` on `hard_draw`. | `test_policy.py`: winning 2-fold M4 / `+600 cp` is never replaced with a `0`/`-40 cp` blunder; `780->500` test still passes. |
| `T-009` | P0 | `ragebait_agent.py`: add `is_fifty_moves()`/`can_claim_fifty_moves()` & `K+N+N vs K` to `hard_draw`, mask non-PV1 `hard_draw` whenever `v1 > 0` (or `v1 >= -15` & `!shark_lock`), scan legal moves if all MultiPV=8 draw. | `test_policy.py`: `HMC=99` winning position avoids 50-move draw; `v1=+80` avoids immediate 3-fold draw. |
| `T-010` | P0 | `ragebait_agent.py` + `test_bm_and_banter.py`: gate `bm_farm_ok` on `mate_in != 1` & `ply_first_700 <= BM_MAX_PLIES_SINCE_700`; preserve forced mate, reject `SEE < 0` hangs, cap extra SF calls `<=3`; update 3 M1 FENs (`L244,245,257`) to crushing `M2/M3` FENs. | `test_bm_and_banter.py`: 0 missed M1s across regression test + 15/15 BM farm tests pass without hanging promoted Queens. |
| `T-011` | P1 | `ragebait_agent.py`: never mark slower mates `bm_eligible` when `0 < pv1.mate_in <= 2`; gate `mate_le_5` behind actual style motifs; require `mate_le_5` when `forced_mate_root=True`. | `test_bm_and_banter.py`: M1/M2 positions never pick slower M4 or `+650 cp` non-mate. |
| `T-012` | P1 | `ragebait_agent.py`: exclude `=R`/`=B` from `bm_eligible`/`safe_mask` unless matching `=Q` stalemates/is strictly inferior; prefer `=Q` over tied `=R`. | `test_bm_and_banter.py`: `=R`/`=B` rejected when `=Q` is winning. |
| `T-013` | P1 | `config.py` (`L310`) + `ragebait_agent.py` (`L1107`): align `BM_MAX_HALFMOVE=35` and drop `forced_mate_root` qualifier. | `test_bm_and_banter.py`: `HMC=36` disables BM window even on non-mate positions. |
| `T-014` | P1 | `ragebait_agent.py`: disable `RATCHET_MAX_DROP_CP` drop trigger when `v1 >= 500` or forced mate; defer `_update_confirmed_peak` until after MultiPV=1 re-search. | `test_bm_and_banter.py`: mate-horizon fluctuation at `+10990` does not trip `ratchet_tripped`. |
| `T-017` | P0 | `probe_book.py`: add `side: chess.Color`, index only `board.turn == line.side`, enforce `map_tier in target_tiers`, RNG tie-break, fix illegal `d4c3`/`f7f6` & Traxler/Smith-Morra traps, validate in `verify_all_lines()`. | `test_bm_and_banter.py` / `probe_book.verify_all_lines()`: 0 cross-side hits, 0 illegal trap moves, `Englund` not returned vs `Club`. |
| `T-019` | P0 | `bayesian_profiler.py`: override `garbage_time=False` when `delta_eff >= 80`; enable losing sandbagger CUSUM/scaled update (`opp_best_cp > -950, raw_cpl <= 8, not in_book, not forced, eval_info >= 0.12`); gate `log_p_clk` off when `omega_pos == 0`. | `test_policy.py`: 15x `0-CPL` moves down a Rook (`-480 cp`) triggers Shark; 3x missed M1 exits Shark lock; existing Jacobian test passes. |
| `T-020` | P0 | `bayesian_profiler.py` + `config.py`: add `and (not in_book)` to CUSUM; set `CUSUM_TAC_GAMMA_MIN=1.10`, `COUNT_MIN=4`, `CP_MIX_BETA[3]=(2.2, 10.5, 75.0)`; require `cusum` or `p_shark>=0.72` or 2 consecutive `>=0.55` for `shark_lock`. | `test_policy.py`: 7 `in_book` moves do not lock Shark; Club false-positive rate drops while Trigger A/B tests pass. |
| `T-021` | P0 | `cadence.py` + `ragebait_agent.py`: add `compute_bot_regime_and_delay() -> tuple[str, float]` (keep `compute_bot_delay() -> float`); pass populated dict (all 6 fields) from `select_move()`. | `test_uci_pool.py` / `test_bm_and_banter.py`: `SNAP_DISRESPECT` & `CLOCK_SQUEEZE` trigger and sync `decision.clock_regime`. |
| `T-022` | P0 | `cadence.py` + `ragebait_agent.py`: clamp non-finite/`<=0` clock to `0.0s`, scale `<15s` delay `<= min(0.05, 0.20*clock)`, drop `0.10s` fallback floor, subtract `compute_s` from `delay_s`. | `test_uci_pool.py`: `clock=0.02s` returns `<=0.004s`; `NaN` clock returns `0.0s`. |
| `T-023` | P1 | `ragebait_agent.py`: gate `classify_clock_tell` on finite positive `move_time_sec`/`base_time_sec` (not `state.clock_active`) and pass all 5 omitted kwargs. | `test_bm_and_banter.py`: `dt=0.15s` fires `rage_premove`; low-clock kwargs fire `rage_2`/`blunder_panic`. |
| `T-024` | P1 | `config.py` + `bayesian_profiler.py`: delay `CLOCK_CADENCE_MOVE=13` (`len >= 5`), smooth `CLOCK_MU_MID=(-4.86,-4.78,-4.82,-4.75)`, reduce `CLOCK_WEIGHT_HUMAN=0.12`. | `test_policy.py`: slow Club moves do not collapse MAP into Beginner/Intermediate. |
| `T-025` | P1 | `bayesian_profiler.py` + `cadence.py`: add finite positive domain & untimed guards (`base <= 0`, `inf`, `NaN`). | `test_policy.py`: `base=inf`, `probe=NaN`, `dt=0.0` raise 0 exceptions and emit 0 `NaN`s. |
| `T-027` | P0 | `policy_net.py`: fall back to `v_bool` in `_masked_distribution` and intersect `safe_mask & v_bool` in `forward()`. | `test_policy.py`: `valid_mask=[T,F*7], safe_mask=[F,T,F*6]` never selects slot `1`. |
| `T-028` | P0 | `policy_net.py`: apply `torch.nan_to_num(x, 0.0, 0.0, 0.0)` and `.masked_fill(~v_mask.unsqueeze(-1), 0.0)` before encoding/attention/pooling. | `test_policy.py`: `NaN` in `valid_mask=False` row produces finite identical logits/values on valid rows. |
| `T-029` | P1 | `policy_net.py`: clamp finite logits `.clamp(-50.0, 50.0)` and fix `bad_row` `log_probs_all`. | `test_policy.py`: large negative masked logits yield finite `log_softmax` & entropy. |
| `T-030` | P1 | `config.py` + `features.py`: finite guards in `compute_delta_max`, `win_prob`, `_clip`, `_is_sound_sacrifice`; compute `entropy`/`expected_elo` from sanitized `probs`. | `test_policy.py`: `NaN` inputs & malformed `probs` produce finite bounded outputs. |
| `T-031` | P1 | `features.py`: align `_estimate_ply` with `max(len(board.move_stack), fen_ply)`. | `test_policy.py`: FEN endgame move at fullmove 40 does not set Bongcloud feature `[50]`. |
| `T-032` | P1 | `features.py` + `ragebait_agent.py`: deduplicate candidates by `uci` & cap `[:K_MULTIPV]` after root search; mark dup slots `valid_mask[i]=False` in `features.py`. | `test_policy.py`: duplicate UCI candidate is masked out and does not collapse `gap12`. |
| `T-033` | P1 | `ragebait_agent.py` + `tests/test_policy.py`: `.eval()` + `requires_grad_(False)` on checkpoint-loaded nets, `torch.inference_mode()` in `select_move()`, fix `test_policy.py:317` (`eval()` + `inference_mode()` + 200-run `p50 < 5.0 ms`, restore `train()` before `backward()`). | `python -m pytest tests/test_policy.py -q` passes `0 failed`. |
| `T-034` | P1 | `policy_net.py:331`: switch `torch.load(..., weights_only=True)`. | `test_policy.py`: `models/ragebait_policy_cycle_3.pt` loads cleanly with `weights_only=True` & `strict=True`. |
| `T-041` *(co)* | P0 | `ragebait_agent.py:569,751-760`: initialize `last_clock_telemetry.opp_rem_s` from `base_time_sec` (not hardcoded `300.0`). | `test_uci_pool.py`: `reset_game(base_time_sec=60)` sets `opp_rem_s=60.0`. |
| `T-058` *(co)* | P0 | `ragebait_agent.py:1733-1736`: guard `opening_shame` on `ply <= 8 and self.last_opp_move_san` (never roast bot's own `1. e4`). | `test_bm_and_banter.py`: White bot ply-1 never emits `opening_shame`. |
| `T-063` *(co)* | P1 | `ragebait_agent.py:1741-1742,1801`: map all 4 FIDE promotions (`KNIGHT`/`BISHOP`/`ROOK`/`QUEEN`); emit `serious_mode_activated` ONCE only when `mode=="serious"`, else `quiet_move_taunt`; emit `underpromotion_bm`/`multi_queen_bm`/`clock_panic`/`opening_blunder`. | `test_bm_and_banter.py`: `=R`/`=B` report `"Rook"`/`"Bishop"`; `serious_mode_activated` fires at most once. |
| `T-095` *(co)* | P1 | `config.py` + `uci_pool.py`: add cross-platform `resolve_stockfish_path()` and bind `STOCKFISH_PATH = resolve_stockfish_path()` (automatically fixes `ragebait_uci.py` & `src/arena.py` without editing them). | `test_uci_pool.py`: resolves `stockfish` on POSIX `PATH` / `/usr/games/stockfish` and `bin/stockfish.exe` on Windows. |

---

### 3.2 Workpack HF1-B (`@hf1-security-backend-fix`)

- **Exclusive Owned Files (2)**: `server.py`, `tests/test_server_concurrency.py`.
- **Assigned Tickets (19 Primary + 5 Co-Slices)**:

| Ticket | Sev | Surgical Fix | Explicit Acceptance Test |
|---|---|---|---|
| `T-039` | P0 | `server.py`: atomic `SessionStore.checkout()` refcount, `MAX_SESSIONS_PER_IP=8`, finished-first (`120s` TTL) & no-cross-IP-active eviction, per-IP rate limits (`20/m` new_game, `90/m` move, `60/m` other -> `429`), `async def index()`. | `test_server_concurrency.py`: 64-session flood from IP-A cannot evict IP-B's active game; rate limit returns `429`. |
| `T-040` | P0 | `server.py`: re-validate move legality inside `session.thread_lock`, guard `/mode`/`/resign`/`/pgn`/`/session`/`/autopsy` when `thread_lock.locked()` (`409` or wait), catch `BaseException` on `new_game` opening move (register after success). | `test_server_concurrency.py`: cancelled `/api/move` leaves board & session consistent; post-cancel retry returns clean `400`/`200` without `AssertionError`. |
| `T-041` | P0 | `server.py`: snapshot/restore `session.agent.profiler` & mutable counters around `observe_opponent_move + select_move` rollback on exception. | `test_server_concurrency.py`: simulated `select_move` failure leaves `profiler.state.move_count` unchanged. |
| `T-042` | P0 | `server.py`: read `STOCKFISH_POOL_WORKERS` (fallback `STOCKFISH_POOL_SIZE`, default `2`); on CPU call `torch.set_num_threads(_env_int("TORCH_NUM_THREADS", 2, 1, 8))` & `set_num_interop_threads(1)`. | `test_server_concurrency.py`: `STOCKFISH_POOL_WORKERS=2` initializes 2 workers. |
| `T-043` | P1 | `server.py`: cache incremental SAN moves on `GameSession` for O(N) `_build_pgn()`, add `asyncio.Semaphore(pool_size*4)` + dedicated `ThreadPoolExecutor`, map `TimeoutError -> 503 Retry-After: 2`, offload lifespan init/close. | `test_server_concurrency.py`: pool exhaustion returns `503` cleanly. |
| `T-044` | P1 | `server.py`: pure ASGI `32768`-byte (`32 KB`) body size cap middleware (`Content-Length` + streaming `receive()`) -> HTTP `413`. | `test_server_concurrency.py`: `>32 KB` POST returns `413`. |
| `T-045` | P1 | `server.py`: set `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, HF-safe `Content-Security-Policy` (`frame-ancestors 'self' https://huggingface.co https://*.hf.space`, NEVER `X-Frame-Options`), `Cache-Control: no-store` on `/api/*`. | `test_server_concurrency.py`: headers verified on `/` and `/api/*`; `X-Frame-Options` absent. |
| `T-046` | P1 | `server.py`: disable `/docs`, `/redoc`, `/openapi.json` by default (`ENABLE_API_DOCS=1` opt-in). | `test_server_concurrency.py`: `GET /docs`, `/redoc`, `/openapi.json` return `404`. |
| `T-047` | P1 | `server.py` + `tests/test_server_concurrency.py`: implement exact `/api/health` contract (§2.1.4) returning `503` when degraded and omitting `weights`/`active_sessions`/`max_sessions`/`engine_pool_size`; update existing health/TTL tests. | `test_server_concurrency.py`: `200` healthy contract + `503` degraded pool test pass. |
| `T-048` | P1 | `server.py`: allowlist `{loc, msg, type}` in `RequestValidationError` (no `Exception: str` or input echo); call `logger.exception(...)` in 500 handler. | `test_server_concurrency.py`: invalid JSON `422` omits echoed payload & Python type strings. |
| `T-049` | P1 | `server.py`: issue `session_token` on `/api/new_game`; validate `X-Session-Token` via `hmac.compare_digest` when supplied (`403` on mismatch) or when `REQUIRE_SESSION_TOKEN=1`. | `test_server_concurrency.py`: wrong `X-Session-Token` returns `403`; valid token succeeds. |
| `T-050` | P1 | `server.py:632-640`: use `dataclasses.replace(session.agent.last_clock_telemetry, ...)` preserving `blunder_streak`, `panic_score`, `z_win`, `cadence_ratio`. | `test_server_concurrency.py`: `last_clock_telemetry` retains tilt fields across `/api/move`. |
| `T-051` | P1 | `server.py`: server-authoritative clocks via `time.monotonic()`, clamp client `human_move_time_sec`, skip/downscale `observe` under `<15s` blitz, flag `time_forfeit` at `0.0`. | `test_server_concurrency.py`: `86400s` client clock spoof is clamped; `0.0s` triggers `time_forfeit`. |
| `T-052` | P1 | `server.py`: reject post-game-over `/api/resign` & `/api/mode` with `400`; reject concurrent `/api/move` on locked session with `409 Conflict`. | `test_server_concurrency.py`: double-resign & post-mate resign return `400`; concurrent move returns `409`. |
| `T-056` | P1 | `server.py`: safe `_env_int`/`_env_float` (no `""` crash / `inf`), read `PORT` (`7860`) & `HOST` in `main()`, fail fast on explicit missing/non-executable `STOCKFISH_PATH`. | `test_server_concurrency.py`: empty env var falls back safely; bogus `STOCKFISH_PATH` raises. |
| `T-067` | P0 | `server.py` + `tests/test_server_concurrency.py`: strip all live telemetry from `_session_snapshot` when `game_over=False`, emit `player_blunder` bool, add `GET /api/autopsy/{session_id}`; update live vs autopsy assertions. | `test_server_concurrency.py`: live `/api/move` omits `eval_cp`/`belief`/`banter_debug` & includes `player_blunder`; `/api/autopsy/{id}` returns full telemetry. |
| `T-069` | P0 | `server.py`: set live `serious_mode = (session.mode == "serious")`, map live internal `"serious"` mood to `"predator"`, expose `shark_lock_triggered`/`shark_lock_ply` in Autopsy only. | `test_server_concurrency.py`: `shark_lock=True` in `ragebait` mode keeps live `serious_mode=False` & `bot_mood != "serious"`. |
| `T-071` | P1 | `server.py`: seed `eval_history=[0]` on Black `new_game`, record post-human & terminal checkmate (`±10990`)/draw (`0`) evals + `blunder_plies`. | `test_server_concurrency.py`: Black `new_game` starts with `[0]`; checkmate ends with `±10990`. |
| `T-072` | P1 | `server.py`: persist `tell_timeline` & `cadence_log` on `GameSession`, emit fresh `resignation` banter (`T-063`) + full autopsy on `POST /api/resign`. | `test_server_concurrency.py`: `/api/resign` returns fresh banter & populated `tell_timeline`/`cadence_log`. |
| `T-002/003/022/034/063` *(co)* | P0/P1 | `server.py`: `503` on `TimeoutError`, `EXPECTED_WEIGHTS_SHA256` opt-in check, `compute_s` subtraction on `delay_s`, `/api/resign` banter wiring. | Covered by `test_server_concurrency.py`. |

---

### 3.3 Workpack HF1-C (`@hf1-roast-ui-fix`)

- **Exclusive Owned Files (8)**:
  `data/humiliation_corpus.json`, `data/transcript_corpus.json`, `src/banter.py`, `web/index.html`, `web/styles.css`, `web/app.js`, `web/sfx.js`, `tests/test_probe_banter.py`.
- **Assigned Tickets (20 Primary + 6 Co-Slices)**:

| Ticket | Sev | Surgical Fix | Explicit Acceptance Test |
|---|---|---|---|
| `T-058` | P0 | `humiliation_corpus.json` (`L1222,1970,2372`), `transcript_corpus.json` (`L3630`), `banter.py`: rewrite `check_delivered_17`, `checkmate_execution_08`, `missed_mate_19`, `bn_139`; forbid `"your {piece}"` in `_BOT_ACTION_TRIGGERS`. | `test_probe_banter.py`: 0 `"your {piece}"` in bot triggers & 0 3rd-person `"Your opponent"` lines. |
| `T-059` | P0 | `banter.py` + `humiliation_corpus.json`: expand `inaccuracy_20cp`, `mistake_80cp`, `blunder_200cp`, `check_delivered`, `quiet_move_taunt` to `>=40` lines; high-priority triggers use same-trigger LRU (never generic fallback); restrict clock-tell fallback to `(clock_tell, "any")`. | `test_probe_banter.py`: 50x `checkmate_execution` never emits `mittens_psyop`; `rage_premove` never emits `long_tank`. |
| `T-060` | P0 | `humiliation_corpus.json`, `transcript_corpus.json`, `banter.py`: strip `mined_receipts.mined_snippets` (eliminates `L122,L186` slurs/profanity); replace `bn_009`; broaden `_validate_guardrails` for illegal-move memes (`icbm`, `knook`, `vaticano`, `siberian swipe`, `omnipotent`, `brick`) & slurs/self-harm. | `test_probe_banter.py`: `_validate_guardrails` blocks memes/slurs and passes 100% of both corpora. |
| `T-061` | P1 | `humiliation_corpus.json` + `banter.py:382`: rewrite all 172 flagged AI-slop/polite lines using `artifacts/critics/team03_roast_comedian.md:58-227` blueprints **reconciled with `CQ-03`** (contractions-first, `<18` words, zero `{eval_pawns}`/`{inferred_tier}`/`centipawn`/polite filler); replace `banter.py:382` fallback with 4 sharp zero-slot lines. | `test_probe_banter.py`: 0 polite phrases (`Thank you`/`Congratulations`/`I respect`/`I hope you learned`), 0 `"centipawn"`. |
| `T-062` | P1 | `humiliation_corpus.json` + `banter.py`: eliminate `"on/via {move_san}"`, `"down {eval_pawns}"`, `"{think_sec} seconds"` -> `"{think_sec}s"`; skip templates requiring missing/defaulted `{piece}`/`{square}`/`{move_san}`. | `test_probe_banter.py`: missing `{piece}`/`{square}` never renders `"Your piece on the board"`. |
| `T-063` | P1 | `humiliation_corpus.json` + `banter.py`: add `resignation`, `quiet_move_taunt`, `underpromotion_bm`, `multi_queen_bm`, `clock_panic`, `opening_blunder` (keeping `bm_promotion_farm` & **85–95% trigger rate**). | `test_probe_banter.py`: all new triggers select clean lines. |
| `T-064` | P1 | `transcript_corpus.json` + `banter.py`: remove/rewrite 22 hardcoded board/clock/stalemate lies & self-owns, fix `"Comback"`, remove `"mittens_psyop"` from `_GENERIC_FALLBACK_TRIGGERS` (use `("quiet_move_taunt", "inaccuracy_20cp", "passive_retreat")`). | `test_probe_banter.py`: 0 `"Comback"` or mid-game `"stalemate"` lies; fallback never emits `"Purr"`/`"Meow"`. |
| `T-068` | P0 | `humiliation_corpus.json`, `banter.py:25`, `web/app.js:224-231`: ban `{cpl_loss}`, `"centipawns"`, `{eval_pawns}`, `{inferred_tier}` from live `banter.text` (`CQ-03`); harden sanitizer regex (`STYLE|TELL|TRIGGER`, `shark_lock`, `serious_mode`, `clock_tell`, `centipawns?`). | `test_probe_banter.py`: 0 live corpus templates contain banned Fog-of-War slots; sanitizer strips mid-string `TELL:`/`shark_lock`. |
| `T-070` | P1 | `web/app.js`: implement `clearAutopsyDOM()` on drawer close & `startNewGame()`, refresh if open after fetch, reset `state.autopsyEvalVisible=true` on New Game & game-over. | Playwright/JS check: closing Autopsy or starting New Game leaves 0 stale DOM telemetry. |
| `T-075` | P1 | `web/app.js`: 5x exponential-backoff retry with `"Waking engine..."` toast in `startNewGame()`; HTTP `404` session expiry auto-recovery across move/resign/mode. | Playwright/mock check: transient `503` retries & recovers; `404` auto-starts fresh session. |
| `T-076` | P1 | `web/app.js`: `state.resigning` guard / disable `#resign-btn`; reconcile `#mode-select` via `POST /api/mode` after in-flight `/api/new_game`. | Playwright check: double-clicking Resign sends 1 request; mode change during `new_game` persists. |
| `T-077` | P1 | `web/app.js`: sync `state.pgn` without async fetch before `copyTextSafe()`, add iOS selection calls, render fallback selectable `<textarea>` on clipboard block. | JS check: `handleShareHumiliation` copies synchronously from `state.pgn`. |
| `T-078` | P1 | `web/sfx.js` + `web/app.js`: persist mute state in `localStorage` (`try/catch`) and sync `#sound-btn` label in `init()`. | Playwright check: mute state survives page reload. |
| `T-079` | P1 | `web/app.js`: suppress `ArrowLeft`/`ArrowRight`/`Home`/`End` & `Ctrl+Shift+D` while `#promo-modal` or `#autopsy-drawer` is open. | Playwright check: arrow keys do not scrub board while modal/drawer is open. |
| `T-082` | P1 | `web/app.js`, `web/index.html`, `web/styles.css`: SVG `#evalAreaGrad` `gradientUnits="userSpaceOnUse"`, remove `preserveAspectRatio="none"` distortion, `10px` `#94a3b8` Y-labels, add X-axis ply ticks. | Playwright/visual check: sparkline dots stay circular & labels readable. |
| `T-083` | P1 | `web/index.html` + `web/styles.css`: add `<clipPath id="avatarClip"><circle cx="60" cy="60" r="52"/></clipPath>`, pull crown tips inward, set `.avatar-shell { overflow: hidden; }`. | Visual check: 0 SVG path protrusion outside `#avatar-ring`. |
| `T-084` | P1 | `web/styles.css`: override Obsidian board coordinate contrast (`#0f172a`/`#f1f5f9`, `11px` bold) and `body[data-board-theme="obsidian"] cg-board square.move-dest:hover` (do not edit `web/vendor/`). | Visual check: coordinates legible & move-dest hover visible. |
| `T-085` | P1 | `web/styles.css`: add `color-scheme: dark;` on `:root` and high-contrast `:focus-visible` outline (`var(--accent)`). | Visual/a11y check: keyboard tab focus ring clearly visible. |
| `T-088` | P1 | `web/styles.css` + `web/index.html`: on `<=640px`, collapse secondary topbar controls into compact menu (`<=56px` bar) or reorder `.villain-card` above `.board-shell` so `#banter-text` is visible above the fold. | Mobile `390x844` screenshot: `#banter-text` & board visible above fold. |
| `T-089` | P1 | `web/styles.css` + `web/index.html`: enforce `>=44x44px` mobile touch targets across topbar, board-toolbar, move-history scrub/plies, and `#close-autopsy-btn` (`@media (max-width: 640px)`). | Mobile `390x844` check: all interactive controls `>=44x44px`. |
| `T-049/051/067/069/071/072` *(co)* | P0/P1 | `web/app.js` + `web/index.html`: send `X-Session-Token`, validate `sessionId`, export `ragebait_match.pgn`, consume `player_blunder`, fetch `/api/autopsy/{id}` ONLY on `Ctrl+Shift+D`, drive `#serious-pill` strictly from `state.mode === "serious"`, plot crimson blunder dots only on human-adverse swings, render `tell_timeline` & `cadence_log`. | Playwright Fog-of-War & Autopsy check passes. |

---

### 3.4 Workpack HF2-A (`@hf2-docker-packager`)

- **Exclusive Owned Files (9)**:
  `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements-hf.txt`, `requirements.txt`, `README.md`, `HOSTING_HF.md`, `HOSTING.md`, `.gitignore`.
- **Assigned Tickets (6 Primary + 5 Co-Slices)**:

| Ticket | Sev | Surgical Fix | Explicit Acceptance Test |
|---|---|---|---|
| `T-091` | P0 | `README.md`: prepend valid HF Spaces YAML frontmatter (`sdk: docker`, `app_port: 7860`, `title`, `emoji`, `colorFrom`, `colorTo`, `pinned`). | YAML frontmatter parses cleanly & specifies `sdk: docker`, `app_port: 7860`. |
| `T-092` | P0 | `Dockerfile` + `docker-compose.yml`: unify port `7860` (`ENV PORT=7860`, `EXPOSE 7860`, `"7860:7860"`), `127.0.0.1` healthcheck, `--proxy-headers --forwarded-allow-ips='*' --limit-concurrency 128 --timeout-graceful-shutdown 6`, 2-vCPU env vars (`STOCKFISH_POOL_WORKERS=2`, `TORCH_NUM_THREADS=2`, `OMP/MKL/OPENBLAS=2`), `read_only: true`, `tmpfs: [/tmp]`, `cpus: "2.0"`. | Docker/compose config validates & exposes `7860` with 2-vCPU env vars. |
| `T-093` | P0 | `Dockerfile`: `useradd -m -u 1000 user` before `COPY`, set `HOME=/home/user`, `XDG_CACHE_HOME=/tmp/.cache`, `TORCH_HOME=/tmp/.cache/torch`, `TMPDIR=/tmp`, `COPY --chown=1000:1000`, `USER 1000`. | `Dockerfile` builds & runs as UID `1000` with read-only rootFS. |
| `T-094` | P1 | `requirements-hf.txt` + `requirements.txt:7` + `Dockerfile`: author minimal CPU-only `requirements-hf.txt` (`chess>=1.11.2`, `numpy`, `fastapi`, `uvicorn`, `pydantic` + CPU `torch` index in `Dockerfile`); update `requirements.txt:7` to `chess>=1.11.2`. | `requirements-hf.txt` has 0 CUDA/`pytest`/`httpx`/`python-chess` deps. |
| `T-096` | P1 | `Dockerfile` + `.dockerignore`: pin `python:3.12-slim-bookworm`, drop `curl`, Python `urllib` healthcheck (`--start-period=30s`), build-time `uciok` check, least-volatile `COPY` order, omit `elo_tilt_stats.json`, harden `.dockerignore` (`**/__pycache__/`, `.venv/`, `*.md`, `GAOKAO_REPORT.json`, `ragebait_uci.py`, `docker-compose.yml`). | Docker build passes `uciok` check & excludes dev/test files. |
| `T-097` | P1 | `HOSTING_HF.md` + `HOSTING.md`: author `HOSTING_HF.md` (HF Docker SDK deploy, Protected/Private Space visibility, `HF_TOKEN` hygiene, `prep_hf_deploy.ps1` staging workflow) and link from `HOSTING.md`. | `HOSTING_HF.md` exists & is linked from `HOSTING.md`. |
| `T-003/042/044/095/099` *(co)* | P0/P1 | `Dockerfile` (`/usr/games` on `ENV PATH`, uvicorn flags) + `.gitignore` (`*.log`, `*.pyo`, `.env`, `.env.*`, `dist/`). | `which stockfish` resolves in container; `.gitignore` updated. |

---

### 3.5 Workpack HF2-B (`@hf2-deploy-ops`)

- **Exclusive Owned File (1)**: `scripts/prep_hf_deploy.ps1`.
- **Assigned Tickets (2 Primary: `T-098`, `T-099`)**:
  - **Requirements**: Build `scripts/prep_hf_deploy.ps1` staging ONLY the clean allowlisted runtime bundle (`README.md`, `Dockerfile`, `.dockerignore`, `requirements-hf.txt`, `server.py`, `src/*.py`, `web/**/*`, `data/humiliation_corpus.json`, `data/transcript_corpus.json`, `models/ragebait_policy_cycle_3.pt`) into a clean staging directory (`dist/hf_space` or `-OutDir`). Enforce:
    1. Every staged file `< 10 MB` (10,485,760 bytes) — zero LFS needed (`T-098`, `T-099`).
    2. Exact `models/ragebait_policy_cycle_3.pt` SHA-256 `DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962`.
    3. Valid `README.md` HF YAML frontmatter (`sdk: docker`, `app_port: 7860`).
    4. Zero `bin/stockfish.exe`, unused `.pt`, `artifacts/`, `scripts/`, `tests/`, `SWARM_*.md`, `.env*`, `*.log`, or `c:\Users\` path strings in staged files.
  - **Explicit Acceptance Test**: Run `pwsh/powershell -File scripts/prep_hf_deploy.ps1` -> exits `0`, prints staged file count & total size (`~2.3 MB`), and passes all 4 gates.

---

### 3.6 Workpack HF2-C (`@hf2-shipgate-qa`)

- **Exclusive Owned Files (3)**:
  `artifacts/hf_shipgate_report.json`, `artifacts/final-gui-hf-desktop.png`, `artifacts/final-gui-hf-mobile.png`.
- **Verification Checklist**:
  1. `python -m pytest -q` -> `0 failed, 0 skipped`, `0` leftover `stockfish.exe` processes.
  2. Live CPU server (`CUDA_VISIBLE_DEVICES="" PORT=7860 STOCKFISH_POOL_WORKERS=2 TORCH_NUM_THREADS=2`):
     - `GET /api/health` -> `200`, exact schema (`device: "cpu"`, `stockfish_ok: true`, `model_sha256`), `Cache-Control: no-store`, no `weights`/`active_sessions`.
     - `GET /docs` -> `404`; CSP `frame-ancestors` allows `huggingface.co`/`*.hf.space`; `X-Frame-Options` absent.
     - Live `/api/new_game` & `/api/move` omit all Fog-of-War keys; `Ctrl+Shift+D` `/api/autopsy/{id}` & `/api/resign` return full autopsy.
  3. Playwright GUI verification (zero console/page errors) + capture `artifacts/final-gui-hf-desktop.png` (`1280x800`) and `artifacts/final-gui-hf-mobile.png` (`390x844`, `#banter-text` & board visible above fold, `>=44px` touch targets).
  4. `scripts/prep_hf_deploy.ps1` dry-run passes (`<10 MB` per file, `0` forbidden files/strings).
  5. Write `artifacts/hf_shipgate_report.json` with exact receipts.

---

## 4. P2-Deferred Register (20 Items)

> All 20 `P2` tickets are cleanly deferred post-HF. Trivial `<5`-line opportunistic cleanups marked `[Opt]` may be folded into the owning workpack only if zero-risk.

| ID | Owner File(s) | Summary & Deferral Rationale |
|---|---|---|
| `T-016` | `src/ragebait_agent.py` | `[Opt]` Minor `is_bm_promo_move` Shark/HMC guard (3 lines). |
| `T-018` | `src/ragebait_agent.py` | Bongcloud disabled in prod; `is_book_move()` deferred. |
| `T-026` | `src/bayesian_profiler.py`, `src/config.py` | Rolling `_move_times` & Beg/Int 85-CPL retuning (risks `test_policy.py` 4-tier separation). |
| `T-035` | `src/policy_net.py` | `[Opt]` `_ensure_nonempty_mask` `K==0` `ValueError` guard (unreachable with `K=8`). |
| `T-036` | `src/policy_net.py` | `valid_mask=None` docstring/audit (all prod callers pass `valid_mask`). |
| `T-037` | `src/features.py` | `_is_sound_sacrifice` excluding `KING` (avoids feature distribution drift vs `cycle_3.pt`). |
| `T-038` | `src/train_rl.py` | `--device cpu` training CLI flag (prod inference unaffected). |
| `T-053` | `server.py` | `[Opt]` Pydantic `ConfigDict(extra="forbid")` (2 lines). |
| `T-054` | `server.py` | `[Opt]` Remove duplicate root `/` `StaticFiles` mount (3 lines). |
| `T-055` | `server.py`, `src/bayesian_profiler.py` | Background 60s reaper & `MAX_GAME_PLIES` deque caps (120s finished-game eviction already in `T-039`). |
| `T-057` | `server.py` | `[Opt]` `CUDA_VISIBLE_DEVICES=""` Windows fix & `WEIGHTS_PATH` env override. |
| `T-065` | `src/banter.py` | `[Opt]` `mate_threat -> check_delivered` alias (1 line); tier-merge & opener ring buffer deferred. |
| `T-066` | `src/banter.py` | `[Opt]` `_clean_slot_value` float clamp & unconditional `self._lock` (3 lines). |
| `T-073` | `web/index.html`, `web/styles.css`, `web/app.js` | Autopsy in-drawer New Game/PGN buttons & scroll lock (`Escape` priority handled in `T-079`). |
| `T-074` | `web/app.js`, `web/styles.css`, `server.py` | Largest-remainder 100% rounding, mood labels, `min-width: 6px` sliver (`"Uncertain"` uniform prior handled in `CQ-02`). |
| `T-080` | `web/app.js` | Lock board during promo modal, clear `#banter-text` on New Game, defer `revokeObjectURL`. |
| `T-081` | `web/sfx.js` | `VillainSFX` `DynamicsCompressorNode` & async `ctx.resume().then(...)`. |
| `T-086` | `web/styles.css` | Muted text WCAG AA `#8da0b8` & dark captured pieces / `.dot-black` polish. |
| `T-087` | `web/styles.css` | Desktop `1440x900` board scaling & `1280x800` topbar wrap polish. |
| `T-090` | `web/styles.css` | `[Opt]` `.autopsy-panel` `height: 100dvh` (1 line). |
