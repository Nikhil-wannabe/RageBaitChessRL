# SWARM_PLAYBOOK.md — RageBaitChessRL Governance

Repo: `c:\Users\nkris\Downloads\RageBaitChessRL` | Shell: Windows PowerShell 5.1 (`;` not `&&`)

## Mandatory Protocols (SOPs 01–09)

1. **SOP-01 Zero-Trust Empirical Evidence & Anti-Mock**: All data, metrics, and pass claims must come from live runs/APIs with raw receipts (HTTP status, stdout, byte sizes, exit codes). Zero fabricated values or placeholders; Gate 0 greps `scripts/mine_*.py` for `mock|dummy|fake|synthetic|fallback`.
2. **SOP-02 Hybrid RL (RTX 4050 6GB VRAM) & Draw-From-Winning Penalty**: Architecture, batch sizes, and buffers must stay safely within 6GB VRAM using hybrid search + RL policy. Enforce a `-1000` terminal penalty for drawing from a winning position to eliminate stalemate/repetition farming.
3. **SOP-03 3-Strike Escalation & Separation of Duties**: Authors never self-approve gates; independent critics/auditors/verifiers gate every phase. Strikes: (1) targeted fix, (2) root-cause revision, (3) halt worker and escalate to `@supervisor`/`@coordinator` for re-architecture or model swap.
4. **SOP-04 Cost & Token Controls**: Strong Reasoning (`gemini-4-neon-*`) ONLY for `supervisor`, `architect`, `researcher-math`, `contrarian-math`, `prog-rl-policy`, `critic-code`, `auditor-rl`; Fast/Light (`gemini-4-hydrogen-*`) mandatory for all others. Ceilings: max 15 tool calls/task unless `@supervisor` grants extension; zero prose fluff; reap workers immediately post-gate; hard cap of 4 RL Training Cycles in Phase 3.
5. **SOP-05 100% Legal FIDE Chess & Board-Replay Gate**: Every mined game, trap/meme UCI line, RL rollout, and Gaokao game must pass move-by-move `python-chess` legality replay. Illegal-move memes (e.g., ICBM) are strictly banned.
6. **SOP-06 Forensic ML & Chess Gaokao KPIs**: Audit every training cycle and release with reproducible forensic ML metrics (loss, entropy, grad norms, VRAM, latency) and Chess Gaokao tier benchmarks (Beginner/Intermediate/Club/Shark) archived as legal PGNs in `artifacts/gaokao_games/`.
7. **SOP-07 On-Demand Micro-Research**: Resolve blockers, API quirks, or domain edge cases via tight, empirical micro-research with verifiable receipts before coding workarounds.
8. **SOP-08 Meta-Process Retro**: After each Gate (0–4), `@supervisor` logs concise failure-mode fixes and workflow improvements under `## Process Retros` before unlocking the next phase.
9. **SOP-09 Git Checkpoints & 5h Hibernation**: `@supervisor` creates verified gate commits and tags (`gate-0-research`, `gate-1-env`, `gate-2-brain`, `gate-3-rl-cycle-N`, `gate-4-release`). `@budget-cfo` maintains `SWARM_CHECKPOINT.md` and `COST_LEDGER.md` for `scripts/nudge-swarm.ps1` (305m default) resume across quota windows until `RELEASE_COMPLETE`.

## Strict File Ownership Boundaries

| Owner | Exclusive Paths / Scope | Forbidden |
|---|---|---|
| `@supervisor` | `SWARM_PLAYBOOK.md`, `.gitignore`, git init/commits/tags (`gate-0-research`..`gate-4-release`) | `COST_LEDGER.md`, `SWARM_CHECKPOINT.md`, `scripts/*`, `data/*`, `research/*`, `src/*`, `tests/*` |
| `@budget-cfo` | `COST_LEDGER.md`, `SWARM_CHECKPOINT.md` | `SWARM_PLAYBOOK.md`, `.gitignore`, git ops, `scripts/*`, `data/*`, `research/*` |
| `@researcher-data` | `scripts/mine_chess_data.py`, `data/elo_tilt_stats.json`, `research/EMPIRICAL_TILT_STUDY.md` | All other paths |
| `@researcher-transcripts` | `scripts/mine_transcripts.py`, `data/transcript_corpus.json`, `research/MEME_AND_FUN_TAXONOMY.md` | All other paths |
| `@ops-automation` | `scripts/nudge-swarm.ps1`, `scripts/nudge-swarm.log` | All other paths |
| Phase 0B–4 Workers | Explicitly scoped files assigned in each worker brief; zero shared-file edits | Any file outside brief ownership |

## Gate Tag Registry

- `gate-0-research` — Empirical mining, corpus/replay verification, math synthesis
- `gate-1-env` — Legal FIDE chess env, Stockfish/engine harness, unit tests
- `gate-2-brain` — Hybrid policy/value brain, 6GB VRAM & legality verification
- `gate-3-rl-cycle-N` — Audited RL training cycles (`N` = 1..4 max) + Gaokao KPIs
- `gate-4-release` — Final verification, web/demo packaging, `RELEASE_COMPLETE`
- `gate-5-v11-brutal-host` — Public hosting, humiliation corpus, BM farming & Villain Theater UI
- `gate-6-hf-ready` — 10-Team Critic Audit, Triage Council, 78 P0/P1 fixes & HF Spaces Docker SDK packaging (`RELEASE_COMPLETE`)

## Process Retros

### Process Retro #1 (Gate 0 — Research & Math Audit)
1. **Waste / Friction**: `researcher-transcripts` incurred 2 retries/extensions from (a) parking silently before finishing `MEME_AND_FUN_TAXONOMY.md` and (b) overwriting 12 Run-1 YouTube transcripts with empty arrays when `/api/timedtext` hit HTTP 429.
2. **Integrity Verified**: Zero mocks or fabricated data (`auditor-data` PASS: 0 forbidden grep hits, 108 live HTTP 200s, 10/10 PGN + 7/7 meme `python-chess` legal replays, 0 PS1 AST errors); `@contrarian-math` caught 7 P0 + 4 P1 spec flaws before a line of engine code was written.
3. **Phase 1–4 Guardrail (Merge-Preserve)**: Every data/eval/artifact script MUST load-and-merge existing persisted JSON records and never clobber valid records with empty arrays on transient API/engine errors.
4. **Phase 1–4 Guardrail (No Silent Park)**: Workers MUST emit `[done]` or `[blocked]` with raw receipts before ending a turn; zero silent parking that forces monitor nudges.
5. **Phase 1–4 Guardrail (v2.0 Math & Compute Invariants)**: Phases 1–4 MUST enforce `RL_PSYCH_MATH.md` v2.0 `P0-1..P0-7` (Loss-From-Winning `-1200` < Draw `-1000`, decoupled Actor + Symlog Critic, MAD/IQR robust advantage clipping, node-budgeted Stockfish pools, clock-informativeness Bayesian gate, decoupled emergency clock).

### Process Retro #2 (Gate 1 — CUDA, Stockfish & Contracts)
1. **Extension / Efficiency**: `@architect` required 1 clean tool-call extension (+6 calls, 0 retries/strikes) solely for the 2.6GB `torch-2.14.1+cu126` CUDA wheel download; zero wasted retries.
2. **Integrity Verified**: Zero mocks or hallucinations (`torch==2.14.1+cu126` on RTX 4050 6GB verified, Stockfish 19 `uciok`/MultiPV-8/Skill 0..20 verified, `5/5` pytest PASS, `50.7 ms/ply` single / `13.0 ms/ply` 6-worker Poisoned-Candy benchmark, 0 leftover `stockfish.exe` processes).
3. **Phase 2 Guardrail (Canonical Contracts & Pool)**: Phase 2 workers MUST import strictly from `src/config.py`, `src/types.py`, and `src/uci_pool.py` (exports in `#34`) and follow `StockfishPool`'s Windows thread-pool pattern over persistent `Threads=1` Stockfish subprocesses.
4. **Phase 2 Guardrail (Separation of Duties)**: `prog-rl-policy` has ZERO write access to `scripts/gaokao.py`, `scripts/wac50.json`, or any auditor/verifier scripts; independent critics and auditors gate Phase 2.
5. **Phase 2 Guardrail (FIDE Legality Replay)**: Every opening/probe/trap UCI line in `src/probe_book.py` (and every simulated/evaluated game) MUST pass `chess.Board().push_uci()` verification with zero `IllegalMoveError`.

### Process Retro #3 (Gate 2 — Policy Brain, Arena & Gaokao Harness)
1. **Execution / Friction**: Zero wasted retries or strikes across all 3 parallel builders (`prog-probe-banter`, `prog-rl-policy`, `prog-arena`); QC caught and fixed `src/types.py` stdlib shadowing during direct `python src/*.py` CLI invocation via `sys.path[0]` root replacement.
2. **Integrity Verified**: Zero mocks or hallucinations (`25/25` full pytest PASS in `10.76s`; `24/24` probe lines / `150` plies legal; `55/55` WAC positions SF19 depth-16 verified; RTX 4050 CUDA `1.917 ms` fwd / `144 MB` peak VRAM; 20-game CUDA smoke run `14.22s`, `113.18 MB` VRAM, `0` thrown wins, mutated SHA-256).
3. **Phase 3 Guardrail (Clean CLI Invocation)**: Invoke all training and evaluation entrypoints via `python -m src.train_rl` / `python scripts/gaokao.py` (with project root first on `sys.path`) so `src/types.py` never shadows Python stdlib `types`.
4. **Phase 3 Guardrail (Zero-Zombie Stockfish Verification)**: After every RL training cycle and Gaokao run, assert `tasklist /FI "IMAGENAME eq stockfish.exe"` reports 0 leftover processes before closing a turn.
5. **Phase 3 Guardrail (Hard 4-Cycle Cap & Forensic Audit)**: Enforce strict `<= 4` RL training cycles (`COST_LEDGER.md`), independent Protocol 06 forensic Gaokao + 3-way A/B audit after every cycle, and immediate checkpoint/tag (`gate-3-rl-cycle-N`).

### Process Retro #4 (Gate 3 Cycle 1 — Baseline Forensic Audit & Hotfix)
1. **Waste / Root Cause**: Cross-module `precomp_eval` dict key mismatch (zeroing `human_sim` CPL -> Move-3 100% Shark lock & `2.97%` free-choice) plus `MultiPV=8` node starvation in Serious/WAC and Jacobian garbage-time compression wasted Cycle 1 training signal; concurrent multi-thread `.to(cuda)` transfer also caused a NaN race caught in integration QC.
2. **Integrity Verified**: Zero mocks or hallucinations confirmed independently via CUDA SHA-256 + L2 weight delta (`||theta_1 - theta_0||_2 = 4.1839`, 62/62 tensors mutated), `80/80` legal `python-chess` Gaokao PGN replays, `55/55` SF19 depth-18 WAC verification, and `34/34` full pytest PASS (0 strikes).
3. **Cycle 2–4 Guardrail (Thread-Safe CUDA Transfers)**: Serialize shared model `.to(device)` transfers under a lock + `torch.cuda.synchronize` and apply finite logit masking (`-1e9` + `safe_mask & valid_mask`) so concurrent `StockfishPool` workers never hit NaN `Categorical` probs.
4. **Cycle 2–4 Guardrail (Focused Serious/WAC Search + Anti-Draw)**: Always enforce focused `MultiPV=1` (24k nodes / `d=18` WAC) under `shark_lock`, `serious_mode`, and `is_wac=True`, escalating to `MultiPV=3` strictly to avoid winning 2-fold/3-fold/stalemate draws (`V1 >= +150 cp`).
5. **Cycle 2–4 Guardrail (Free-Choice & Telemetry Gate)**: Before accepting any training cycle, verify `free_choice_pct >= 15%` in `train_metrics_cycle_N.json`, canonical `precomp_eval` / `board.copy(stack=True)` wiring, and `0` leftover `stockfish.exe` processes.

### Process Retro #5 (Gate 3 Cycle 2 — RTX 4050 RL Convergence & Bayes Calibration)
1. **Waste / Friction**: `CP_MIX` raw-CPL vs win-prob-linearized `delta_eff` mismatch caused borderline `80.0%` (`48/60`) Move-10 Bayes in Cycle 2 (`#82`), resolved cleanly in `src/config.py` (`#91` -> `90.00%` seed 2026 / `88.33%` unseen seed 3030); Claude third-party HTTP 429 quota hit triggered clean fallback back to Gemini models.
2. **Integrity Verified**: Zero mocks or hallucinations (`#85` `80/80` PGNs legal + verified Skill-20 K+R checkmate win, `0` thrown wins, `53/55` WAC `96.36%`; `#86` L2 weight delta `10.87` + input-gradient audit proving `#1` positive shift `+1.070` on `poisoned_candy`).
3. **Cycle 3 Guardrail (Warm-Start & Statistical Power)**: Warm-start Cycle 3 from `models/ragebait_policy_cycle_2.pt` (`ppo_epochs=8`, `--ab-games 48`) to lock `trained_vs_init` `trap_reward p < 0.05` alongside `total_reward p < 0.01` and `Bayes >= 88%`.
4. **Cycle 3 & Phase 4 Guardrail (Model Quota Hygiene)**: Stay on Gemini models (`gemini-4-hydrogen-low` Fast / `gemini-4-neon-high` Strong) to avoid third-party Claude 429 interruptions and preserve quota.
5. **Phase 3 Exit Guardrail (Early Stop on 100% Pass)**: Exit Phase 3 immediately after Cycle 3 (well under the 4-cycle hard cap) once 100% of Protocol 06 KPIs pass independent forensic audit, proceeding straight to Phase 4 release packaging.

### Process Retro #6 (Gate 3 Cycle 3 — Early Exit & Full Protocol 06 Pass)
1. **Efficiency / Early Exit**: Warm-starting Cycle 3 from `models/ragebait_policy_cycle_2.pt` (`ppo_epochs=8`, calibrated `delta_eff` `CP_MIX`) cleared 100% of Protocol 06 KPIs (A–E) with `0` strikes and `0/512` training thrown wins, unlocking Early Exit at Cycle `3/4` and saving Cycle 4 compute.
2. **Integrity Verified**: Zero mocks or hallucinations confirmed independently (`#109`, `#110`): combined L2 weight delta `15.2926` (`62/62` tensors), monotonic input-gradient semantics (`poisoned_candy +0.117 -> +1.186 -> +1.955`), `80/80` legal PGN replays (`0/80` throws `>=+500 cp`, `S5 100% / S10 90% / S15 80% / S20 100% non-loss`), `53/55` WAC (`96.36%`), `53/60` Bayes (`88.33%`), and 48-game 3-Way A/B dominance (`p=0.0309` vs init, `p=0.0001`/`0.0374` vs PV1).
3. **Phase 4 Guardrail (Production Weights Pinning)**: Pin default inference weights across `server.py`, `ragebait_uci.py`, and release docs strictly to `models/ragebait_policy_cycle_3.pt` (SHA-256 `daa081fa...`).
4. **Phase 4 Guardrail (Local / CC0 Asset Compliance)**: Serve all chess pieces, audio, fonts, and frontend scripts locally with zero broken external CDNs and document every third-party/CC0 asset in `ASSETS_LICENSE.md`.
5. **Phase 4 Guardrail (Zero-Error E2E & Clean Shutdown)**: Require 0 browser console/network errors in Playwright E2E and deterministic `stockfish.exe` teardown on exit/lifespan shutdown in both `server.py` and `ragebait_uci.py`.

### Process Retro #7 (Gate 4 — Final Release v1.0)
1. **Peer-to-Peer E2E Velocity**: Independent Playwright E2E (`@tester-e2e`) immediately caught a `200x402` CSS `cg-board` width squish and handed off directly to `@prog-simple-gui` (`#117` -> `#118`), resolving it to crisp `520x520` in 15s with zero coordinator overhead and zero strikes.
2. **End-to-End Integrity Verified**: Zero mocks or hallucinations across all 5 gates (Gate 0 -> Gate 4): 20/20 legal `ragebait_uci.py` plies, 5-move live Chromium play on RTX 4050 CUDA (`models/ragebait_policy_cycle_3.pt`, SHA-256 `daa081fa...`), 0 console/page/HTTP>=400 errors, 0 leftover `stockfish.exe` zombies, and `artifacts/final-gui.png` (`87,947 B`).
3. **Final Cost & Governance Scorecard**: 18 total workers spawned (`7` Strong, `11` Fast), `0` strikes, Early Exit at RL Cycle `3/4`, and `RELEASE_COMPLETE` persisted in `SWARM_CHECKPOINT.md` so `scripts/nudge-swarm.ps1` halts cleanly.
4. **Future RL+GUI Swarm Lesson 1 (Contract Schemas First)**: Lock typed cross-module dict/dataclass contracts and explicit box-sizing (`520x520` fixed board containers) before parallel implementation to prevent silent telemetry drops and flex-layout regressions.
5. **Future RL+GUI Swarm Lesson 2 (Independent Forensic Gates)**: Separating builders from read-only forensic auditors (`auditor-data`, `auditor-rl`, `auditor-gaokao`, `tester-e2e`) paired with mandatory merge-preserve/zero-zombie checks guarantees production-grade RL + GUI delivery without reward hacking or fabricated results.

### Process Retro #8 (Gate 6 — 10-Team Critic Audit, Triage Council & HF Spaces Docker SDK)
1. **Audit Funnel & Multi-Wave Scale**: 10 specialized critic teams (`20` read-only agents across Waves 1A–1C) surfaced `145` raw findings, deduplicated by the 4-agent Triage Council into `99` unique tickets (`27` Binding P0, `51` Binding P1, `20` P2 deferred, `1` rejected) and partitioned into zero-overlap workpacks (`HF1-A/B/C`, `HF2-A/B`, `HF2-C` Ship-Gate QA) — `30` wave agents spawned & reaped with `0` strikes.
2. **Quota Failover & Windows Thread-Local Traps**: Mid-wave Gemini quota exhaustion (`15%` remaining) was handled via live `swarm{action:"model"}` failover to Claude 5.5 (`claude-opus-5-5-high` / `claude-sonnet-5-5-low`) without losing worker context, then restored once Gemini reset. Integration QA caught Windows OpenMP thread-local `torch.set_num_threads()` drift inside `asyncio.to_thread` (`server.py`), fixed by pinning CPU threads on both the lifespan thread and `engine_executor` worker initializer.
3. **End-to-End Ship-Gate Integrity Verified**: Zero mocks or fabricated receipts (`artifacts/hf_shipgate_report.json`): `72/72` pytest PASS (`0` failed/skipped), CPU-only HF simulation (`PORT=7860`, `CUDA_VISIBLE_DEVICES=""`, `2` threads) `1.743 ms` p50 forward latency, unchanged `models/ragebait_policy_cycle_3.pt` SHA-256 (`daa081fa...`), `6`-session concurrent load (`1431.41 ms` p95, `0` HTTP 5xx, `0` leaks), adversarial API fuzz (`400`/`403`/`404`/`413`/`422`/`429`, `0` HTTP 500s), Playwright desktop (`1280x800`, `100%` roast rate, live Fog-of-War + `Ctrl+Shift+D` Autopsy verified) and mobile (`390x844`, `0` overflow/touch-target/console errors), `scripts/prep_hf_deploy.ps1 -DryRun` exit `0` (`46` files, `2.446 MB`, max `1.491 MB` < 10 MB, `0` leaks), `docker_daemon: unavailable` honestly recorded, and `0` leftover `stockfish.exe`.
4. **Operational Guardrail (Windows Subprocess Env & Concurrent Teardown)**: Never use PowerShell `$env:VAR=""` when empty-string env semantics are required (PowerShell deletes the var); pass `CUDA_VISIBLE_DEVICES=""` explicitly via Python `subprocess` env dicts, and forbid global `taskkill` of `stockfish.exe` while sibling waves run concurrently.
5. **Operational Guardrail (Allowlist Pre-Flight & Non-Root Docker Parity)**: Gate every Hugging Face Spaces release through `scripts/prep_hf_deploy.ps1` enforcing allowlist-only staging, immutable model SHA-256, `< 10 MB` non-LFS file ceilings, zero local-path/token leaks, and UID 1000 `HOME=/tmp` read-only rootFS Docker parity.

