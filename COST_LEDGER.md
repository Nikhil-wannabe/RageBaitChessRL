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
