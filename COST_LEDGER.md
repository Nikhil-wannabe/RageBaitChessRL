# COST_LEDGER.md — RageBaitChessRL

## Protocol 04: Cost & Token Controls
- **Strong Reasoning ONLY**: `supervisor`, `architect`, `researcher-math`, `contrarian-math`, `prog-rl-policy`, `critic-code`, `auditor-rl`
- **Fast/Light (`gemini-4-hydrogen-*`) MANDATORY**: All other agents
- **Hard Ceilings**: Max 15 tool calls/worker without `@supervisor` extension; zero prose fluff; instant reaping after gate passes.

## RL Training Cycle Counter
- **Cycles Used**: `3 / 4 — EARLY EXIT` (HARD CAP: 4 RL Training Cycles in Phase 3; Cycle 4 saved)

## Agent Spawn & Cost Ledger

| Agent | Model Tier | Exact Model ID | Phase | Status | Retries / Strikes | Reap Timestamp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `monitor` | Fast | `gemini-4-hydrogen-low` | Wave 0A | Active | 0 / 0 | — |
| `supervisor` | Strong | `gemini-4-neon-xhigh` | Wave 0A | Active | 0 / 0 | — |
| `budget-cfo` | Fast | `gemini-4-hydrogen-low` | Wave 0A | Active | 0 / 0 | — |
| `researcher-data` | Fast | `gemini-4-hydrogen-medium` | Wave 0A | Reaped | 0 / 0 | 2026-12-16 12:15:44 |
| `researcher-transcripts` | Fast | `gemini-4-hydrogen-medium` | Wave 0A | Reaped | 2 / 0 | 2026-12-16 12:15:44 |
| `ops-automation` | Fast | `gemini-4-hydrogen-medium` | Wave 0A | Reaped | 0 / 0 | 2026-12-16 12:15:44 |
| `researcher-math` | Strong | `gemini-4-neon-xhigh` | Wave 0B | Reaped | 1 / 0 | 2026-12-16 12:15:44 |
| `contrarian-math` | Strong | `gemini-4-neon-xhigh` | Wave 0B | Reaped | 0 / 0 | 2026-12-16 12:15:44 |
| `auditor-data` | Fast | `gemini-4-hydrogen-low` | Gate 0 | Reaped | 0 / 0 | 2026-12-16 12:15:44 |
| `architect` | Strong | `gemini-4-neon-xhigh` | Phase 1 | Reaped | 0 / 0 (1 ext +6) | 2026-12-16 12:31:29 |
| `prog-probe-banter` | Fast | `gemini-4-hydrogen-medium` | Phase 2 | Reaped | 0 / 0 | 2026-12-16 12:44:37 |
| `prog-rl-policy` | Strong | `gemini-4-neon-xhigh` | Phase 2 | Reaped | 0 / 0 | 2026-12-16 12:44:37 |
| `prog-arena` | Fast | `gemini-4-hydrogen-medium` | Phase 2 | Reaped | 0 / 0 (1 CLI QC) | 2026-12-16 12:44:37 |
| `trainer-gpu` | Fast | `gemini-4-hydrogen-medium` | Phase 3 (Cycle 1–3) | Reaped | 0 / 0 | 2026-12-16 16:39:58 |
| `tester-gaokao` | Fast | `gemini-4-hydrogen-medium` | Phase 3 (Cycle 1–3) | Reaped | 0 / 0 | 2026-12-16 16:39:58 |
| `auditor-rl` | Strong | `gemini-4-neon-xhigh` | Phase 3 (Cycle 1–3) | Reaped | 0 / 0 | 2026-12-16 16:39:58 |
| `auditor-gaokao` | Fast | `gemini-4-hydrogen-low` | Phase 3 (Cycle 1–3) | Reaped | 0 / 0 | 2026-12-16 16:39:58 |
| `critic-code` | Strong | `gemini-4-neon-xhigh` | Phase 3 (Hotfix) | Reaped | 0 / 0 | 2026-12-16 13:24:38 |
| `contrarian-math-2` | Strong | `gemini-4-neon-xhigh` | Phase 3 (Hotfix) | Reaped | 0 / 0 | 2026-12-16 13:24:38 |
| `prog-arena-2` | Fast | `gemini-4-hydrogen-medium` | Phase 3 (Hotfix) | Reaped | 0 / 0 | 2026-12-16 13:24:38 |
| `prog-rl-policy-2` | Strong | `gemini-4-neon-xhigh` | Phase 3 (Hotfix) | Reaped | 0 / 0 | 2026-12-16 13:24:38 |
| `prog-rl-policy-3` | Strong | `gemini-4-neon-xhigh` | Phase 3 (Cycle 2 Polish) | Reaped | 0 / 0 | 2026-12-16 14:44:59 |
| `prog-simple-gui` | Fast | `gemini-4-hydrogen-medium` | Phase 4 | Reaped | 0 / 0 (1 CSS fix) | 2026-12-16 16:47:55 |
| `tester-e2e` | Fast | `gemini-4-hydrogen-medium` | Phase 4 | Reaped | 0 / 0 | 2026-12-16 16:47:55 |

## Final Totals (Phases 0–4)
- **Total Agents Spawned**: 18 (Strong: 7, Fast: 11)
- **Active**: 3 (`monitor`, `supervisor`, `budget-cfo`) | **Reaped**: 15
- **Total Strikes**: 0
- **Retries / Extensions**: `researcher-transcripts` (2), `researcher-math` (1), `architect` (1 ext +6), `prog-arena` (1 CLI QC), `prog-simple-gui` (1 CSS fix)
- **RL Training Cycles**: `3 / 4 — EARLY EXIT` (Cycle 4 saved)

## v1.1 Upgrade (gate-5-v11-brutal-host)
- **Tool-Call Budget**: Max 18 tool calls per phase worker

| Agent | Model Tier | Exact Model ID | Phase | Status | Retries / Strikes | Reap Timestamp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `monitor` | Default/Strong -> Fast (Quota Failover) | `claude-sonnet-5-5-low` (was `gemini-4-neon-xhigh`) | Standing | Active | 0 / 0 | — |
| `supervisor` | Strong (Restored) | `gemini-4-neon-high` | Standing (COO) | Active | 0 / 0 | — |
| `budget-cfo` | Fast (Restored) | `gemini-4-hydrogen-low` | Standing (CFO) | Active | 0 / 0 | — |
| `researcher-humiliation` | Fast | `gemini-4-hydrogen-medium` | Phase 0 | Reaped | 0 / 0 | 2026-12-16 18:06:26 (Gate 0B passed, 0 P0/P1, 350 lines) |
| `critic-roast` | Fast | `gemini-4-hydrogen-medium` | Phase 0 (Gate 0B) | Reaped | 0 / 0 | 2026-12-16 18:06:26 (Gate 0B passed, 0 P0/P1) |
| `prog-bm-banter` | Strong | `gemini-4-neon-xhigh` | Phase 1 | Reaped | 0 / 0 | 2026-12-16 18:26:26 (Phase 1B APPROVED, 0 P0/P1) |
| `prog-host-backend` | Fast | `gemini-4-hydrogen-medium` | Phase 1 | Reaped | 0 / 0 | 2026-12-16 18:26:26 (Phase 1B APPROVED, 0 P0/P1) |
| `prog-ui-overhaul` | Strong | `gemini-4-neon-xhigh` | Phase 1 | Reaped | 0 / 0 | 2026-12-16 18:26:26 (Phase 1B APPROVED, 0 P0/P1) |
| `critic-chess-bm` | Strong | `gemini-4-neon-xhigh` | Phase 1B (Critic #2) | Reaped | 0 / 0 | 2026-12-16 18:26:26 (APPROVED, 0 P0/P1) |
| `critic-infra-sec` | Strong | `gemini-4-neon-xhigh` | Phase 1B (Critic #3) | Reaped | 0 / 0 | 2026-12-16 18:26:26 (APPROVED, 0 P0/P1) |
| `critic-ux-theater` | Strong | `gemini-4-neon-xhigh` | Phase 1B (Critic #4) | Reaped | 0 / 0 | 2026-12-16 18:26:26 (APPROVED, 0 P0/P1) |
| `critic-ui-visual` | Strong | `gemini-4-neon-xhigh` | Phase 1B (Critic #5) | Reaped | 0 / 0 | 2026-12-16 18:26:26 (APPROVED, 0 P0/P1) |
| `tester-e2e-v11` | Fast | `gemini-4-hydrogen-medium` | Phase 2 (E2E) | Reaped | 0 / 0 | 2026-12-16 18:29:30 (Phase 2 E2E passed: 42/44 pytest, 6-move desktop+mobile E2E, 0 errors, 6/6 banter, 0 new zombies) |

## v1.1 Final Totals (gate-5-v11-brutal-host)
- **Total Agents Spawned (v1.1)**: 13 (Strong: 8 incl. `monitor`, `supervisor`, 2 builders, 4 critics; Fast: 5 incl. `budget-cfo`, `researcher-humiliation`, `critic-roast`, `prog-host-backend`, `tester-e2e-v11`)
- **Active (Standing)**: 3 (`monitor`, `supervisor`, `budget-cfo`) | **Reaped**: 10
- **Total Strikes**: 0

## Gate 6: 10-Team Critic Audit & HF Spaces Prep (gate-6-hf-ready)

| Agent | Model Tier | Exact Model ID | Phase | Status | Retries / Strikes | Reap Timestamp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `monitor` | Default/Strong -> Fast (Quota Failover) | `claude-sonnet-5-5-low` (was `gemini-4-neon-xhigh`) | Standing | Active | 0 / 0 | — |
| `supervisor` | Strong (Restored) | `gemini-4-neon-high` | Standing (COO) | Active | 0 / 0 | — |
| `budget-cfo` | Fast (Restored) | `gemini-4-hydrogen-low` | Standing (CFO) | Active | 0 / 0 | — |
| `c01-chess-strength` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team01_chess_strength.md) |
| `c01-chess-fuzzer` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team01_chess_fuzzer.md) |
| `c02-bm-stalemate-hunter` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team02_bm_stalemate.md) |
| `c02-bayes-cadence-critic` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team02_bayes_cadence.md) |
| `c03-roast-comedian` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team03_roast_comedian.md) |
| `c03-banter-fuzzer` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team03_banter_fuzzer.md) |
| `c04-feature-edge-auditor` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team04_feature_edges.md) |
| `c04-rl-cpu-bench` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1A) | Reaped | 0 / 0 | 2026-12-18 13:05:46 (team04_rl_cpu_bench.md) |
| `c05-xss-path-auditor` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1B) | Reaped | 0 / 0 | 2026-12-18 13:12:54 (team05_xss_path.md) |
| `c05-api-fuzzer` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1B) | Reaped | 0 / 0 | 2026-12-18 13:12:54 (team05_api_fuzzer.md) |
| `c06-lifecycle-auditor` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1B) | Reaped | 0 / 0 | 2026-12-18 13:12:54 (team06_lifecycle.md) |
| `c06-load-tester` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1B) | Reaped | 0 / 0 | 2026-12-18 13:12:54 (team06_load_tester.md) |
| `c07-fog-leak-hunter` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1B) | Reaped | 0 / 0 | 2026-12-18 13:12:54 (team07_fog_leaks.md) |
| `c07-state-sfx-critic` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1B) | Reaped | 0 / 0 | 2026-12-18 13:12:54 (team07_state_sfx.md) |
| `c08-desktop-visual` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1C) | Reaped | 0 / 0 | 2026-12-18 13:18:43 (team08_desktop_visual.md + 2 PNGs) |
| `c08-mobile-ergonomics` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1C) | Reaped | 0 / 0 | 2026-12-18 13:18:43 (team08_mobile_ergonomics.md + 1 PNG) |
| `c09-size-lfs-auditor` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1C) | Reaped | 0 / 0 | 2026-12-18 13:18:43 (team09_size_lfs.md) |
| `c09-portability-auditor` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1C) | Reaped | 0 / 0 | 2026-12-18 13:18:43 (team09_portability.md) |
| `c10-hf-container-critic` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Wave 1C) | Reaped | 0 / 0 | 2026-12-18 13:18:43 (team10_hf_container.md) |
| `c10-hf-metadata-ops` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Wave 1C) | Reaped | 0 / 0 | 2026-12-18 13:18:43 (team10_hf_metadata.md) |
| `triage-lead` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Triage Council) | Reaped | 0 / 0 | 2026-12-18 13:40:40 (01_dedup_inventory.md) |
| `triage-repro-verifier` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Triage Council) | Reaped | 0 / 0 | 2026-12-18 13:40:40 (02_repro_receipts.md) |
| `triage-tradeoff-arbiter` | Strong | `gemini-4-neon-xhigh` | Gate 6 (Triage Council) | Reaped | 0 / 0 | 2026-12-18 13:40:40 (03_arbitration.md) |
| `triage-workpack-planner` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Triage Council) | Reaped | 0 / 0 | 2026-12-18 13:40:40 (MASTER_CRITIC_LEDGER.md) |
| `hf1-engine-cpu-fix` | Strong (Quota Failover) | `claude-opus-5-5-high` (was `gemini-4-neon-xhigh`) | Gate 6 (Team HF-1) | Reaped | 0 / 0 | 2026-12-24 21:54:57 (HF1-A complete, 72 tests green, 0 zombies) |
| `hf1-security-backend-fix` | Strong (Quota Failover) | `claude-opus-5-5-high` (was `gemini-4-neon-xhigh`) | Gate 6 (Team HF-1) | Reaped | 0 / 0 | 2026-12-24 21:54:57 (HF1-B complete, 72 tests green, 0 zombies) |
| `hf1-roast-ui-fix` | Strong (Quota Failover) | `claude-opus-5-5-high` (was `gemini-4-neon-xhigh`) | Gate 6 (Team HF-1) | Reaped | 0 / 0 | 2026-12-24 21:54:57 (HF1-C complete, 72 tests green, 0 zombies) |
| `coordinator` | Strong (Quota Failover) | `claude-opus-5-5-high` (was `gemini-4-neon-xhigh`) | Standing (Coord) | Active | 0 / 0 | — |
| `hf2-docker-packager` | Strong | `gemini-4-neon-high` | Gate 6 (Team HF-2) | Reaped | 0 / 0 | 2026-12-24 22:09:11 (HF2-A complete) |
| `hf2-deploy-ops` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Team HF-2) | Reaped | 0 / 0 | 2026-12-24 22:09:11 (HF2-B complete, -DryRun exit 0) |
| `hf2-shipgate-qa` | Fast | `gemini-4-hydrogen-medium` | Gate 6 (Team HF-2) | Reaped | 0 / 0 | 2026-12-24 22:09:11 (HF2-C SHIP-GATE PASS, 72/72 pytest, 0 zombies) |

## Gate 6 Final Totals (gate-6-hf-ready)
- **Total Wave Agents Spawned & Reaped**: 30 (20 Critics [Waves 1A/1B/1C] + 4 Triage Council + 3 Team HF-1 + 3 Team HF-2)
- **Standing Agents**: 3 (`monitor`, `supervisor` [`gemini-4-neon-high`], `budget-cfo` [`gemini-4-hydrogen-low`])
- **Total Strikes**: 0 | **Leftover Zombies**: 0 `stockfish.exe`
