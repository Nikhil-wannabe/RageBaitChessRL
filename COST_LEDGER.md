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
| `monitor` | Default/Strong | `gemini-4-neon-xhigh` | Standing | Active | 0 / 0 | — |
| `supervisor` | Strong | `gemini-4-neon-xhigh` | Standing (COO) | Active | 0 / 0 | — |
| `budget-cfo` | Fast | `gemini-4-hydrogen-low` | Standing (CFO) | Active | 0 / 0 | — |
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
