# RageBaitChessRL v1.1 — Phase 1B Critique: UX Theater, Fog-of-War, Cadence, Audio & Frontend Contract

- **Auditor:** `@critic-ux-theater` (Critic #4)
- **Status:** `APPROVED` (0 P0, 0 P1, 2 minor P2 remaining after Phase 1B patch re-audit)
- **Audited Files:** `web/index.html`, `web/styles.css`, `web/app.js`, `web/sfx.js`, cross-checked against `server.py` and Interface Contract `#8`.
- **Re-Audit Verification:** `node --check web/sfx.js` (`0`), `node --check web/app.js` (`0`), static XSS scan (`0` sinks), full line-by-line inspection of all 5 P1 fixes + 3 P2 fixes applied by `@prog-ui-overhaul` (`#32`).

---

## Executive Summary

Live Fog-of-War DOM isolation, XSS/DOM safety, blunder-detection sign math (for both White and Black), promotion UCI formatting, `chessground` legal dests mapping, and keyboard scrubbing focus guards passed on initial audit (`0 P0`).

Initial adversarial tracing uncovered **5 P1 bugs** across async race conditions, Web Audio mute/capture handling, and server-client banter/resign contracts (`#29`). `@prog-ui-overhaul` remediated all **5 P1s** plus **3 P2 polish items** (`#32`). Re-audit confirms **0 P0 and 0 P1 remain — APPROVED for Phase 1B signoff.**

---

## Checklist Scorecard (Final Re-Audit)

| Area | Status | Notes |
|---|---|---|
| 1. Strict Live Fog-of-War | **PASS** | `#autopsy-drawer` (`hidden` + `.hidden` `display: none !important`) strictly wraps `[data-testid="eval-bar"]`, `[data-testid="belief-bar"]`, `[data-testid="toggle-eval-btn"]`, `[data-testid="eval-chart"]`, `clock_regime`/`clock_tell`, `#cadence-log`, and `banter_debug`. `[data-testid="banter-text"]` displays sanitized `banter.text` only via `textContent`. |
| 2. XSS & DOM Safety | **PASS** | Zero `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, or unsafe SVG injection in `web/app.js` or `web/sfx.js`. All dynamic DOM/SVG nodes use `textContent`, `createElement`/`createElementNS`, and allow-listed piece codes. |
| 3. Cadence, Typewriter & Timer Races | **PASS** | Fixed (`P1-1`, `P1-2`, `P1-3`): monotonic `requestGen`/`modeGen`/`typewriterGen` tokens, immediate `sleepCancels` promise resolution + `#promo-modal` dismissal + `.blunder-pulse` cleanup in `cancelPendingWork()`, full `GET /api/session/{id}` reconciliation on mid-cadence Resign, and immediate board lock/session reset at start of `startNewGame()`. |
| 4. Web Audio SFX & Autoplay Safety | **PASS** | Fixed (`P1-4`): lazy gesture-only `AudioContext` inside `try/catch`, all voices routed via `this._masterGain -> ctx.destination`, immediate `silenceNow()` (gain=0 + `ctx.suspend()`) on mute, heartbeat cleared on game-over/new-game/mute, mutually exclusive human check/capture/move SFX, and verified blunder sting sign for both White (`prev - new >= 150`) and Black (`new - prev >= 150`). |
| 5. Board Ergonomics & Contract Alignment | **PASS** | Fixed (`P1-5`): `session_id`/`game_id`, `legal_dests`, `e7e8q`, `captured`, White-perspective `eval_history`, `Ctrl+Shift+D`, `<input>`/`<select>`/`<textarea>` arrow guards, `lastBanterKey` deduplication (zero stale banter re-typing/re-chiming on quiet moves, human checkmate, or resign), and full untruncated roast recording for Share Humiliation. |

---

## Findings

### P0 Findings
None.

### P1 Findings (ALL RESOLVED & VERIFIED in `#32`)

> **Resolution Summary:** All 5 P1 findings below were patched by `@prog-ui-overhaul` in `web/app.js` and `web/sfx.js` (`#32`) and re-verified (`0 P0`, `0 P1` remaining):
> - `P1-1`: **RESOLVED** (`state.modeGen` + `reqSid` guard on `/api/mode`, `preserveMode` on `ingestTelemetryFromResponse`).
> - `P1-2`: **RESOLVED** (`reconcileSessionSnapshot` via `GET /api/session/{id}` in `handleResign` success & `wasBusy` catch paths, `recordCadence: false`).
> - `P1-3`: **RESOLVED** (`state.sleepCancels`, `state.cancelPromo`, `.blunder-pulse` cleanup in `cancelPendingWork()`, pre-modal `myGen`/`reqSid` capture, pre-fetch reset/lock in `startNewGame()`).
> - `P1-4`: **RESOLVED** (`this._masterGain -> ctx.destination`, `silenceNow()` gain=0 + `ctx.suspend()` on mute, mutually exclusive human check/capture/move SFX).
> - `P1-5`: **RESOLVED** (`makeBanterKey` + `recordAndRevealBanter` deduplication via `state.lastBanterKey`, clean human-end/resign lines pushed to `roastHistory` before typewriter).

#### `[P1-1]` Mode-Switch Race Condition & Mid-Cadence Mode Clobber *(RESOLVED)*
- **Files:** `web/app.js:1498-1519`, `web/app.js:1070-1132`, `server.py:664-681`
- **Root Cause:**
  1. The `#mode-select` `change` listener sends `POST /api/mode` with no `sessionId` or monotonic generation check. Because `server.py` acquires `session.lock` in `/api/mode`, switching mode during an in-flight `/api/move` queues on the server; if the user clicks New Game before `/api/mode` resolves, the stale response overwrites the new game's `state.seriousMode`, `#serious-pill`, and villain mood. Rapid mode toggles can also apply out-of-order.
  2. If the user switches mode during `handleHumanMove`'s `sleepCancellable` cadence delay, `/api/mode` updates the UI to the new mode, and then `handleHumanMove` resumes and calls `ingestTelemetryFromResponse(data)` with pre-switch `data.serious_mode`/`data.bot_mood`, silently reverting `#serious-pill` and villain mood out of sync with `<select id="mode-select">` and the backend.
- **Required Fix:**
  - Add monotonic `state.modeGen = 0` (increment on every mode change and in `startNewGame()`).
  - In `#mode-select` handler, capture `const reqSid = state.sessionId; const myModeGen = ++state.modeGen;` and discard responses when `reqSid !== state.sessionId || myModeGen !== state.modeGen`.
  - In `handleHumanMove`, capture `const moveModeGen = state.modeGen;` before `fetch("/api/move")`. When calling `ingestTelemetryFromResponse`, if `state.modeGen !== moveModeGen`, do not let stale move telemetry revert `state.seriousMode`, `#serious-pill`, or override `"serious"` mood.

#### `[P1-2]` Mid-Cadence Resign Desyncs Board, Move History, and Autopsy Drawer
- **Files:** `web/app.js:1320-1368`, `server.py:684-718`
- **Root Cause:**
  - `handleHumanMove` optimistically pushes the human move onto `state.chess` (line 1049) while `server.py` pushes both human and bot replies onto `session.board`/`session.move_history`.
  - If the user clicks **Resign** during `fetch("/api/move")` or `sleepCancellable`, `cancelPendingWork()` aborts `handleHumanMove`, and `POST /api/resign` returns only `{session_id, game_id, game_over, result, termination, banter, banter_debug, pgn}` without `fen`, `move_history`, `captured`, `eval_history`, or `belief`.
  - Consequently, the board shows only the half-move, Move History misses the last 1–2 plies, `pgn` mismatches the board, and the auto-opened Autopsy drawer shows stale pre-move telemetry. On `/api/resign` failure while `wasBusy`, `state.chess` remains permanently mutated with the unconfirmed move.
- **Required Fix:**
  - In `handleResign()`, capture `const wasBusy = state.busy;` before `cancelPendingWork()`.
  - After `POST /api/resign` succeeds (or in `catch` if `wasBusy`), fetch `GET /api/session/${sid}` (guarded by `myGen === state.requestGen`) and sync `state.chess.load(snap.fen)`, `state.moveHistory`, `rebuildFenHistory`, `state.captured`, `state.lastLiveMove`, `state.pgn`, `state.evalCp`, `state.evalHistory`, `state.belief`, `state.mapTier`, `state.trapsSprung`, `state.bmPromotionsDone`, and `state.openingName` cleanly (without duplicate `cadenceLog`/`roastHistory` entries) before rendering and opening Autopsy.

#### `[P1-3]` New Game Startup Window, Open Promotion Modal & Stuck `blunder-pulse` Lifecycle Races
- **Files:** `web/app.js:154-171`, `web/app.js:280-291`, `web/app.js:932-968`, `web/app.js:1024-1041`, `web/app.js:1185-1245`
- **Root Cause:**
  1. `startNewGame()` does not clear `state.sessionId = null`, does not reset `state.chess = new Chess()`, does not reset `state.seriousMode = (state.mode === "serious")`, and does not lock `state.cg` via `renderBoardState()` before `await fetch("/api/new_game")`. During new-game load (especially Play Black while Stockfish computes ply 1), clicking Resign or changing Mode hits the old session, the strip label briefly displays stale `"RageBaitRL (Serious)"`, and old pieces remain draggable.
  2. `handleHumanMove` captures `myGen` *after* `await askPromotion(piece.color)`, and `cancelPendingWork()` does not dismiss an open `#promo-modal`.
  3. `cancelPendingWork()` clears timeouts without removing `.blunder-pulse` from `#board-frame` or resolving pending `sleepCancellable` promises (`false`).
- **Required Fix:**
  - Track `state.cancelPromo = null` and `state.pendingSleepResolvers = new Set()`. In `cancelPendingWork()`, invoke & clear all sleep resolvers with `false`, dismiss any open promotion modal via `state.cancelPromo?.()`, and call `$("board-frame")?.classList.remove("blunder-pulse")`.
  - Capture `const myGen = state.requestGen;` at the start of `handleHumanMove` before `await askPromotion(...)`, and return immediately if `myGen !== state.requestGen` after `askPromotion` resolves.
  - At the top of `startNewGame()`, set `state.sessionId = null; state.seriousMode = state.mode === "serious"; state.chess = new Chess();` and call `renderBoardState()` before `await fetch("/api/new_game")`.

#### `[P1-4]` Web Audio Mute Does Not Silence Active Audio Immediately + Human Capture Double-SFX
- **Files:** `web/sfx.js:8-63, 76-303`, `web/app.js:1061-1062`
- **Root Cause:**
  1. All oscillator/noise nodes in `VillainSFX` connect directly to `ctx.destination` with no master `GainNode` and no `ctx.suspend()` on mute. Toggling `SFX: Off` during an active blunder sting (0.54s), game-over chord (0.63s), or heartbeat double-thump (0.30s) allows ongoing audio to finish playing instead of silencing immediately.
  2. `web/app.js:1061-1062` calls BOTH `sfx.playMove()` and `sfx.playCapture()` on human captures, and never calls `sfx.playCheck()` when the human gives check.
- **Required Fix:**
  - In `VillainSFX`, create `this._masterGain = this._ctx.createGain()` connected to `this._ctx.destination` inside `_ensureContext()`, route every sound method's terminal node to `this._masterGain`, and add `silenceNow()` (immediately setting `_masterGain.gain` to `0` at `ctx.currentTime` and suspending `this._ctx` inside `try/catch` with `.catch(() => {})`). Call `silenceNow()` in `setMuted(true)` and when `toggleMute()` transitions to muted; restore gain to `1` and resume on unmute/`unlock()`.
  - In `web/app.js:1061-1062`, replace the two lines with mutually exclusive audio selection matching bot moves: `if (state.chess.inCheck()) sfx.playCheck(); else if (moveObj.captured) sfx.playCapture(); else sfx.playMove();`.

#### `[P1-5]` Persistent `session.banter` Re-Types & Re-Chimes on Every Quiet Move, Human Checkmate & Resign
- **Files:** `web/app.js:870-879, 1013-1021, 1148-1151, 1349-1355`, `server.py:393-396, 586-589, 699`
- **Root Cause:**
  - `server.py` retains `session.banter` from the last turn whenever a bot move emits no new banter, when the human delivers checkmate/stalemate, or on `/api/resign`.
  - `web/app.js` unconditionally pushes `data.banter.text` to `state.roastHistory` and runs `revealBanterTypewriter(roastText, !isBlunder)` on every move — wiping and re-typing the same stale roast with `sfx.playRoast()` on quiet moves, re-playing an old bot taunt after human checkmate, and re-typing the old move roast on Resign instead of the resignation line.
  - On move-0 Resign, the fallback resignation roast is not pushed to `state.roastHistory`, so clicking Share Humiliation mid-typewriter copies a truncated string from `#banter-text`.
- **Required Fix:**
  - Track `state.lastBanterKey = ""` (reset in `startNewGame()`). Compute `banterKey = `${data.banter_debug?.line_id || ""}::${roastText}`` (when `roastText` is non-empty).
  - Only push to `state.roastHistory` and call `revealBanterTypewriter` when `roastText` is new (`banterKey !== state.lastBanterKey`).
  - When `state.gameOver && !data.bot_move_uci` (human ended the game) and banter did not change, reveal a clean human-win/draw line (and record it in `state.roastHistory`) instead of re-typing a stale taunt.
  - In `handleResign()`, only reuse `data.banter.text` if its `banterKey !== state.lastBanterKey`; otherwise use the resignation line and push it to `state.roastHistory` so `pickTopRoast()` always returns the full untruncated roast.

---

### P2 Findings (Non-Blocking Polish)

- **`[P2-1]` *(RESOLVED in `#32`)* 5 Hz Captured-Tray DOM Churn (`web/app.js`):** Split out `updateClocksOnly()` for the 200ms clock tick.
- **`[P2-2]` *(RESOLVED in `#32`)* Error Rollback Leaves Rejected `lastLiveMove` Highlighted (`web/app.js`):** Saved/restored `prevLastLiveMove` in `handleHumanMove` catch block.
- **`[P2-3]` *(RESOLVED in `#32`)* Unchecked `res.ok` on PGN Export (`web/app.js`):** Added `if (!res.ok) throw` check on `/api/pgn` export.
- **`[P2-4]` Defense-in-Depth Banter Sanitizer (`web/app.js:224-231`):** Optional enhancement to also strip mid-string `\b(?:TRIGGER|TELL)\s*:\s*[A-Za-z0-9_]+\b`.
- **`[P2-5]` Mate-in-N Eval Display (`web/app.js`):** Optional enhancement to align `renderEvalBar` mate-in-N formula with backend mate encoding (`10000 - ply` vs `11000 - 10*mate`).

---

## Final Verdict

**APPROVED** — 0 P0, 0 P1 remaining. Ready for v1.1 Phase 1B signoff.
