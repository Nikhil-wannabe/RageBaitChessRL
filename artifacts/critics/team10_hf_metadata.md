# Team 10 Audit: HF Metadata, Readiness, Privacy & Cold-Wake (`c10-hf-metadata-ops`)

## Summary
- **P0**: 2 | **P1**: 5 | **P2**: 0
- **Verified Clean**:
  - `server.py:48,814-816`: Static mounts (`/static` and `/`) serve only `web/`; `/data/humiliation_corpus.json`, `/src/`, and `/models/` are not exposed via static routes.
  - `web/index.html:8-10`, `web/app.js:961,1082,1186,1372,1476,1604,1678,1701`: Zero hardcoded `localhost` or `127.0.0.1` URLs; all API/asset paths are relative (`/api/...`, `/static/...`), safe for `.hf.space` HTTPS iframe.

## Tickets

`C10M-01` | `P0` | `README.md:1` | `README.md` has no YAML frontmatter (starts directly with `# RageBaitChessRL`), so Hugging Face Spaces Docker SDK cannot read `title`, `emoji`, `colorFrom`, `colorTo`, `sdk`, `app_port`, or `pinned`. | Prepend HF Spaces YAML frontmatter to `README.md`: `---\ntitle: RageBaitChessRL\nemoji: ♟️\ncolorFrom: red\ncolorTo: gray\nsdk: docker\napp_port: 7860\npinned: false\n---`.

`C10M-02` | `P0` | `Dockerfile:5,41,46` | `Dockerfile` hardcodes `ENV PORT=8000` and `EXPOSE 8000` (and `server.py:822` defaults to `8000`), which mismatches HF Spaces `app_port: 7860` and causes 502/503 routing failures on cold-wake. | Change `Dockerfile:5,41` to `PORT=7860` and `EXPOSE 7860` (or keep `PORT=8000` and set `app_port: 8000` in `README.md` frontmatter).

`C10M-03` | `P1` | `HOSTING.md:1-66` | `HOSTING_HF.md` does not exist (`Test-Path HOSTING_HF.md` -> `False`), and `HOSTING.md` only covers Cloudflare Tunnel, Docker/VPS, Railway, and Fly.io—missing HF Spaces Protected-Space visibility setup (keeping source/roast corpus private while `.hf.space` URL is public), `HF_TOKEN` secret hygiene, and staging-to-prod workflow. | Add `HOSTING_HF.md` (and link it from `HOSTING.md`) documenting HF Spaces `sdk: docker` deploy, Protected/Private Space visibility vs public `.hf.space` URL, HF Secrets (`HF_TOKEN` never in repo), and staging Space workflow.

`C10M-04` | `P1` | `server.py:565-581` | `/api/health` calls `_require_ready()` (503 only if `pool` or `policy_net` is `None`) and returns HTTP `200` even when `stockfish_ok` is `False` (`len(pids) != state.pool_size`). Also `src/uci_pool.py:836-837` checks `e.pid is not None` rather than live process health, and `server.py:576` reports `weights_sha256` (not `model_sha256`) while omitting `banter_engine`/`probe_book`/`cadence` checks. | In `server.py:565-581`, return HTTP `503` when `not stockfish_ok` or `state.banter_engine is None` / `state.probe_book is None`, verify live worker `poll() is None` in `StockfishPool`, and include `model_sha256` alias if expected by monitors.

`C10M-05` | `P1` | `server.py:481` | `FastAPI(title="RageBaitChessRL", version=APP_VERSION, lifespan=lifespan)` leaves `/docs`, `/redoc`, and `/openapi.json` enabled by default, exposing full API schema and endpoint surface on the public `.hf.space` URL. | Set `docs_url=None, redoc_url=None, openapi_url=None` on `FastAPI(...)` in `server.py:481` (or gate behind an env flag disabled in production).

`C10M-06` | `P1` | `web/app.js:1372-1462` | On cold-wake after 48h HF free-tier sleep, `startNewGame()` (`init()` -> `app.js:1742`) calls `fetch("/api/new_game")` with no retry/backoff; an HTTP 503 or non-JSON HF wake page throws at `app.js:1382`, leaving `state.sessionId = null` and the board unplayable until manual reload. | Add bounded exponential-backoff retry (e.g. 5 retries on `502`/`503`/network/JSON-parse failure) in `startNewGame()` with a "Waking engine..." status toast.

`C10M-07` | `P1` | `web/app.js:1186-1318` | When a container restarts after idle sleep or `SESSION_TTL_SEC=1800` expires, `/api/move` (`server.py:295`) returns HTTP `404` (`"Unknown session_id"`). `handleHumanMove()` (`app.js:1200,1308-1318`) undoes the move and shows a toast, leaving `state.sessionId` bound to the dead ID so every subsequent move/resign/export fails. | In `handleHumanMove()` (`app.js:1200`), `handleResign()` (`app.js:1486`), and `mode-select` (`app.js:1689`), detect `res.status === 404`, clear `state.sessionId`, notify the user, and call `startNewGame()` to recover cleanly.
