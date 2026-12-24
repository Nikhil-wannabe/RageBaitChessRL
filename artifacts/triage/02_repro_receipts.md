# RageBaitChessRL — Independent Verification & Repro Receipts (`02_repro_receipts.md`)

- **Author**: `@triage-repro-verifier` (Triage Council)
- **Scope**: All **46** items in `VERIFY_QUEUE` (`28` claimed P0 + `18` disputed/high-impact P1 from `01_dedup_inventory.md`) + `pytest` baseline + `tests/test_server_concurrency.py` API contract receipts.
- **Summary**: **45 `CONFIRMED`** | **1 `DOWNGRADE_TO_P1`** (`T-061`) | **0 `DOWNGRADE_TO_P2`** | **0 `FALSE_POSITIVE`**
- **Process Hygiene**: `tasklist /FI "IMAGENAME eq stockfish.exe" /NH` -> `INFO: No tasks are running which match the specified criteria.` (0 leftover `stockfish.exe`).

---

## 1. Pytest Baseline & Existing API Test Assertions

### 1.1 `python -m pytest -q` Baseline
- **Result**: `43 passed, 1 failed, 1 warning in 32.96s`
- **Only Failure**: `tests/test_policy.py::test_policy_and_value_net_cuda_perf_vram_fp16_and_init_checkpoint` (line 317)
  - `AssertionError: Forward latency 3.161 ms exceeded 2.0 ms budget`
  - `[CUDA METRICS] device=NVIDIA GeForce RTX 4050 Laptop GPU actor_params=297857 critic_params=87010 total=384867 latency_ms=3.161 peak_vram_mb=144.07 init_pt_bytes=1557661`

### 1.2 Existing API Contract Assertions (`tests/test_server_concurrency.py`)
For `CQ-02`, `CQ-04`, and `CQ-05`, `tests/test_server_concurrency.py` currently asserts:
- **`GET /api/health`** (`L40-50, L158-160, L228`):
  - `status_code == 200`, `data["status"] == "ok"`, `data["version"] == "1.1.0"`, `data["weights"] == "models/ragebait_policy_cycle_3.pt"`, `data["weights_sha256"] == expected_sha`, `data["stockfish_ok"] is True`, `data["engine_pool_size"] >= 1`, `data["max_sessions"] >= 1`, `data["active_sessions"] == 0` (after TTL expiry), `x-content-type-options == "nosniff"`.
- **`POST /api/new_game`** (`L60-65`):
  - `session_id`, `game_id == sid`, `cadence_delay_sec == bot_delay_sec`.
- **`POST /api/move`** (`L67-80, L192-206`):
  - `session_id`, `game_id`, `cadence_delay_sec == bot_delay_sec`, `len(move_history) == 2`, `move_history[0]["uci"]`, `bot_move_uci`, `eval_history` (`isinstance(list)` and `len >= 2`), `captured` keys `{"white", "black", "material_diff"}`.
  - v1.1 fields asserted: `bot_mood` (in `BOT_MOODS`), `opening_name`, `bm_promotions_done`, `traps_sprung`, `banter`, `banter_debug`.
- **`GET /api/session/{sid}` & `GET /api/pgn/{sid}`** (`L91-95, L128-131, L146-147, L163, L208-210, L229`):
  - Direct GET path with `session_id` in URL (`/api/session/{sid}`, `/api/pgn/{sid}`).
  - `test_four_concurrent_sessions_isolated` opens 4 concurrent sessions from `127.0.0.1` in `ThreadPoolExecutor(max_workers=4)`.

---

## 2. Claimed P0 Verification Receipts (28 Items)

| ID | Verdict | Exact `file:line` & Raw Verification Receipt |
|---|---|---|
| `T-001` | `CONFIRMED` | `src/uci_pool.py:142-144` skips `upperbound`/`lowerbound`; `L478-481` overwrites `latest_by_rank[rank]`; `L494` `seen_ucis` drops dup moves; `L510` only uses `bestmove_uci` if `not candidates`. Runtime 1-FEN `MultiPV=8, nodes=24000` stdout: `T-001 depths: [8, 8, 7, 7, 7, 7, 7, 7] ranks: [1, 2, 3, 4, 5, 6, 7, 8]` (mixed depths). |
| `T-002` | `CONFIRMED` | `src/uci_pool.py:340-341` `pid` returns `self._proc.pid` without `is_alive`; `L356-359` `_readline()` omits `self._closed = True` on EOF; `L438-443` lacks `board.is_valid()`; `L836-837` `worker_pids` uses `e.pid is not None`; `L840-848` `acquire()` re-enqueues `eng` without `is_alive` check/respawn. |
| `T-003` | `CONFIRMED` | `src/uci_pool.py:356` unbounded `stdout.readline()`; `L844` unbounded `self._available.get()`; `L742` `close()` acquires `self._lock` (same lock as search `L459`); `L750` gates termination on `proc.stdin is not None`; `L912-916` serial `eng.close()`; `Dockerfile:46` lacks `--timeout-graceful-shutdown`. |
| `T-005` | `CONFIRMED` | `src/ragebait_agent.py:936` checks `is_pv1_only or self.profiler.state.shark_lock` (not `halfmove_clock >= 70`), running MultiPV=8 then re-searching MultiPV=1 at `L1018`; `L1284-1292` runs `evaluate_poisoned_candy` with `PC_LIVE_CHILD_NODES`/`PC_LIVE_BAIT_NODES` and no `<30s` skip or `movetime_ms` cap. |
| `T-008` | `CONFIRMED` | `src/ragebait_agent.py:345` `is_rep = scratch.is_repetition(2) or scratch.can_claim_threefold_repetition()`; `L1121` lumps into `creates_draw`; `L1145-1156` picks `best_non_draw_idx` (`>= 0` or `>= -50`) with no max eval-drop cap, even under `serious_mode` (`L1160`) & `tactical_override` (`L1167`). |
| `T-009` | `CONFIRMED` | `src/ragebait_agent.py:338-346` omits `can_claim_fifty_moves()`/`is_fifty_moves()` and `K+N+N vs K`; `L1049` only triggers anti-draw escalation on `len(candidates) == 1`; `L1143` `need_anti_draw` requires `v1 >= ANTI_DRAW_MASK_MIN_EVAL_CP` (`150`). |
| `T-010` | `CONFIRMED` | `src/ragebait_agent.py:1254-1264` `bm_farm_ok` omits `tactical_override`/`forced_mate` & `BM_MAX_PLIES_SINCE_700`; `L1628-1639` skips `is_mate_now` (`if is_mate_now: continue`), searches up to `promo_moves[:8]` + `passed_pawn_moves[:4]` at `PC_TRAIN_CHILD_NODES` (3500) requiring only `post_cp >= BM_FARM_POST_MIN_EVAL_CP` (800) with no SEE check. |
| `T-017` | `CONFIRMED` | `src/probe_book.py:258-260` indexes without `board.turn == line.side`; `L217,219` has `"d4c3"`, `"f7f6"`; `L344` deterministic sort. Runtime stdout: `T-017 after 1.e4 Club: {'uci': 'e7e5', 'line_name': 'Vienna Gambit', ...}` (cross-contamination), `T-017 Traxler 4...Bc5: (0.62, 0.28, 0.06, 0.004)` (`FallIntoTrap`), `T-017 Englund vs Club: ... Vienna Gambit`. |
| `T-019` | `CONFIRMED` | `src/bayesian_profiler.py:299-308,411,435,485`. Runtime stdout: `T-019 15x 0-CPL at -480cp shark_lock: False shark_prob: 0.2867 deltas: 0` (disables CPL/CUSUM/drift/`shark_exit_streak` while `log_p_clk` runs ungated). |
| `T-020` | `CONFIRMED` | `src/bayesian_profiler.py:435` omits `not in_book`. Runtime stdout: `T-020 7x in_book shark_lock: True cusum: True shark_prob: 0.9284` (7 `in_book=True` moves locks Shark at 92.84%). |
| `T-021` | `CONFIRMED` | `src/ragebait_agent.py:1405-1412` passes `move_info=chosen_cand` (`CandidateMove`) to `cadence.compute_bot_delay()`, which reads 6 missing fields (`cadence.py:126-132`: `opp_cpl_cp`, `quiet_devastating`, `trap_sprung`, `gamma`, `increment_sec`, `opp_low_clock`), and `L1404` overwrites `delay_s` while leaving `regime` from `_fallback_regime_and_delay`. |
| `T-022` | `CONFIRMED` | `src/cadence.py:117-119` returns `0.01..0.05s` when `< 15s` (exceeding clock `<=0.05s`; `NaN < 15.0` is `False`); `ragebait_agent.py:443` has `max(0.10, ...)`; `server.py:617,647` echoes un-decremented `bot_clock_sec`; `web/app.js:1221-1223` overwrites `state.botClockSec`. |
| `T-027` | `CONFIRMED` | `src/policy_net.py:124-127,143` falls back to `mask_bool` (`safe_mask`) instead of `v_bool`. Runtime stdout: `T-027 forward logits[0,:3]: [-3.40e+38, -0.5147, -3.40e+38] act: [1] probs[0,:3]: [0.0, 1.0, 0.0]` (selects invalid padded slot 1). |
| `T-028` | `CONFIRMED` | `src/policy_net.py:99-105,266-283` lacks `nan_to_num` / `~v_mask` zeroing before `cand_encoder`. Runtime stdout: `T-028 logits2_nan: True v2_nan: True` when `x2[0,1,0]=NaN` and `valid_mask[0,1]=False`. |
| `T-039` | `CONFIRMED` | `server.py:248-298` `store.get()` drops `store._lock` before `async with session.lock`, `add()` evicts oldest idle session globally at `MAX_SESSIONS=64`; `L673-704` `/api/new_game` has 0 rate limit/per-IP cap; `L807` sync `def index()`. |
| `T-040` | `CONFIRMED` | `server.py:727-739` checks legality before `to_thread` without re-checking inside `session.thread_lock` (`L610-613`); `set_mode`/`resign_game`/`get_pgn`/`get_session` skip `thread_lock`; `new_game` `L702` catches `Exception` not `BaseException`. |
| `T-041` | `CONFIRMED` | `server.py:623-641` mutates `session.agent.profiler` via `observe_opponent_move()` before `select_move()` with no rollback on exception; `src/ragebait_agent.py:569` `self.last_clock_telemetry = ClockTelemetry()` defaults `opp_rem_s=300.0`. |
| `T-042` | `CONFIRMED` | `server.py:50,459` reads `STOCKFISH_POOL_SIZE` (default `4`), ignores `STOCKFISH_POOL_WORKERS`, and has 0 `torch.set_num_threads` / `set_num_interop_threads` calls; `Dockerfile:7` & `docker-compose.yml:12` set `STOCKFISH_POOL_SIZE=4`. |
| `T-058` | `CONFIRMED` | `data/humiliation_corpus.json:1222` (`"Your opponent's king..."`), `L1970` (`"your {piece} on {square}"`), `L2372` (`"Tell your {piece} on {square}..."`); `data/transcript_corpus.json:3630` (`"Your opponent is also human."`); `src/ragebait_agent.py:1733-1736,1787` falls back to `bot_move_san` when `last_opp_move_san` is `None`. |
| `T-059` | `CONFIRMED` | `src/banter.py:29-36,309-350` (`BANTER_DEDUP_WINDOW=40`, 25 lines/trigger). Runtime stdout: 26th `checkmate_execution` -> `mittens_psyop scheming 'I am batting your pieces off the table one by one.'`; `rage_premove` -> `long_tank 'Keep burning 1.5-second chunks; time trouble suits your pani'`. |
| `T-060` | `CONFIRMED` | `data/humiliation_corpus.json:122` (`"Am I gay or am I stupid?"`), `L186` (`"fuck this stupid game... its retarded"`); `data/transcript_corpus.json:2460` (`"Brick check: you actually played it. Respect."`); `src/banter.py:193-195` `_validate_no_icbm` checks only `"icbm"`. |
| `T-061` | `DOWNGRADE_TO_P1` | Defect **100% confirmed** (`total=350 contractions=2 (0.57%) centipawn=44 tier_level=36 polite=13`, fallback `banter.py:382` `"Interesting choice. Let's see how you defend this."`). Downgraded to **P1** (high-impact UX/tone rot, not a crash/security/FIDE/Fog-of-War leak). |
| `T-067` | `CONFIRMED` | `server.py:339-388` `_session_snapshot()` unconditionally emits `eval_cp`, `eval_history`, `move_history[*].eval_cp`, `belief`, `map_tier`, `serious_mode`, `cadence_delay_sec`, `clock_regime`, `clock_tell`, `banter_debug` while `game_over=False`. |
| `T-068` | `CONFIRMED` | `data/humiliation_corpus.json:372,506,512` embeds `{inferred_tier}`, `{cpl_loss}`, `{eval_pawns}`; `web/app.js:224-231` `sanitizePlayerBanter()` only strips `STYLE_/TELL_/TRIGGER_` tokens and leading `TRIGGER:/TELL:`, missing mid-string `TELL:`/`shark_lock`/`serious_mode`. |
| `T-069` | `CONFIRMED` | `server.py:358,405,751-752` & `src/ragebait_agent.py:1008-1011,1831` leak Bayesian `shark_lock` into `serious_mode=True` and `bot_mood="serious"` during `mode="ragebait"` and `POST /api/mode`; `web/app.js:1067-1073` unhides `#serious-pill`. |
| `T-091` | `CONFIRMED` | `README.md:1-10` starts with `# RageBaitChessRL`, lacking HF Spaces YAML frontmatter (`sdk: docker`, `app_port: 7860`). |
| `T-092` | `CONFIRMED` | `Dockerfile:5` `PORT=8000`, `L41` `EXPOSE 8000`, `L44` `localhost` healthcheck, `L46` lacks `--proxy-headers --forwarded-allow-ips='*'`; `docker-compose.yml:10` `"8000:8000"`, `L12` `STOCKFISH_POOL_SIZE: "4"`. |
| `T-093` | `CONFIRMED` | `Dockerfile:36-39` `useradd` omits `-u 1000`, uses `USER appuser` instead of `USER 1000`, omits `HOME`/`XDG_CACHE_HOME`/`TORCH_HOME`/`TMPDIR`, and runs `chown -R` after `COPY`. |

---

## 3. Disputed / High-Impact P1 Verification Receipts (18 Items)

| ID | Verdict | Exact `file:line` & Raw Verification Receipt |
|---|---|---|
| `T-011` | `CONFIRMED` | `src/ragebait_agent.py:1124-1127` `mate_le_5` sets `bm_eligible=True` even when PV1 is Mate-in-1; `L1168-1170,1278` admit `bm_eligible` under `tactical_override`. (Confirmed P1: causes missed M1s.) |
| `T-012` | `CONFIRMED` | `src/ragebait_agent.py:1176` `underpromo_ok = cand.bm_eligible if cand.is_underpromotion_knight else True` ignores `=R`/`=B` promotions. |
| `T-023` | `CONFIRMED` | `src/ragebait_agent.py:764` gates `classify_clock_tell` on `state.clock_active`; `L782-788` omits `opp_rem_sec`, `prev_opp_cpl_cp`, `blunder_streak`, `ply`, `best_eval_cp`. |
| `T-034` | `CONFIRMED` | `src/policy_net.py:331` uses `weights_only=False`. Runtime stdout: `torch.load('models/ragebait_policy_cycle_3.pt', map_location='cpu', weights_only=True)` -> `T-034 weights_only=True keys: 5` (loads cleanly). (Confirmed P1.) |
| `T-044` | `CONFIRMED` | `server.py:481-508` has zero request body size limit; `Dockerfile:46` omits `--limit-concurrency`. |
| `T-045` | `CONFIRMED` | `server.py:484-488` sets only `X-Content-Type-Options: nosniff`; missing CSP, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`. |
| `T-047` | `CONFIRMED` | `server.py:565-581` `/api/health` always returns HTTP 200 (even if `stockfish_ok=False`) and exposes `weights`, `weights_sha256`, `active_sessions`, `max_sessions`, `engine_pool_size` (see §1.2 for test assertions). |
| `T-049` | `CONFIRMED` | `server.py:783-803` exposes `session_id` in GET URLs (`/api/pgn/{session_id}`, `/api/session/{session_id}`); `web/app.js:1082,1701,1707` uses them & sets `a.download = 'ragebait_${state.sessionId}.pgn'` (see §1.2 for test assertions). |
| `T-050` | `CONFIRMED` | `server.py:632-640` constructs fresh `ClockTelemetry(...)` omitting `blunder_streak`, `panic_score`, `z_win`, `cadence_ratio`. |
| `T-052` | `CONFIRMED` | `server.py:742-780` `resign_game()` lacks `session.resigned`/`board.is_game_over()` check; `set_mode()` lacks game-over check. |
| `T-056` | `CONFIRMED` | `server.py:50-52` `int(os.environ.get("STOCKFISH_POOL_SIZE", "4"))` crashes on `""`, `float(os.environ.get("SESSION_TTL_SEC", "1800"))` accepts `inf`; `L821-822` `main()` ignores `PORT`/`HOST`. |
| `T-063` | `CONFIRMED` | `server.py:762-780` `/api/resign` emits no resignation banter; `src/ragebait_agent.py:1801` maps Bishop/Rook -> `"Queen"`; `L1741-1742` re-fires `serious_mode_activated` on every quiet move. |
| `T-071` | `CONFIRMED` | `server.py:631,659,663-668,697-700` skips terminal eval when `decision is None`, copies pre-move `eval_cp` on human `move_history`, omits `[0]` on Black `new_game`; `web/app.js:783-797` uses undirected `Math.abs(...) >= 150`. |
| `T-075` | `CONFIRMED` | `web/app.js:1372-1462` `startNewGame()` has zero retry/backoff; `L1186-1200` `handleHumanMove()` has no HTTP `404` auto-recovery. |
| `T-094` | `CONFIRMED` | `requirements-hf.txt` missing (`Test-Path` -> `False`); `requirements.txt:4-12` pins `cu126` & `python-chess>=1.11.2`; `pip show python-chess` -> `Version: 1.999` stub. |
| `T-095` | `CONFIRMED` | `src/config.py:17` hardcodes `STOCKFISH_PATH = BIN_DIR / "stockfish.exe"` (used by `ragebait_uci.py:93`, `src/arena.py:822`); `Dockerfile:3-10` omits `/usr/games` from `ENV PATH`. |
| `T-098` | `CONFIRMED` | `bin/stockfish.exe` = `103,046,300` B (`98.273 MB`, untracked); `models/ragebait_policy_cycle_3.pt` = `1,563,945` B (`1.491 MB` < 10 MB); 4 unused tracked `.pt` checkpoints = `6,249,776` B (`5.960 MB`). |
| `T-099` | `CONFIRMED` | `.gitattributes` missing (`Test-Path` -> `False`); 0 git blobs >= 10 MB (`git rev-list`); hardcoded `c:\Users\nkris` in `scripts/mine_humiliation.py:9`, `scripts/mine_transcripts.py:14`, `scripts/nudge-swarm.ps1:13-14`, `scripts/nudge-swarm.log:3,9`. |
