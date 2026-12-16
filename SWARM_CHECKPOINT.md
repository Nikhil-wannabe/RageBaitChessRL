# SWARM_CHECKPOINT.md — RageBaitChessRL

## Current State
- **Phase**: Phase 3 Cycle 2 Complete (`gate-3-rl-cycle-2` ready) -> Next: Phase 3 Cycle 3/4 warm-start from `models/ragebait_policy_cycle_2.pt`
- **Target Directory**: `c:\Users\nkris\Downloads\RageBaitChessRL`
- **Active Workers**:
  - `monitor` (Fast, `gemini-4-hydrogen-low`)
  - `supervisor` (Strong, `gemini-4-neon-xhigh`)
  - `budget-cfo` (Fast, `gemini-4-hydrogen-low`)
  - `trainer-gpu` (Fast, `gemini-4-hydrogen-medium`)
  - `tester-gaokao` (Fast, `gemini-4-hydrogen-medium`)
  - `auditor-rl` (Strong, `gemini-4-neon-xhigh`)
  - `auditor-gaokao` (Fast, `gemini-4-hydrogen-low`)
- **Completed Gates**: `gate-0-research` (commit `950d86ea`), `gate-1-env` (commit `2a0b97da`), `gate-2-brain`, `gate-3-rl-cycle-1` (commit `e87e7e7f`), `gate-3-rl-cycle-2` (PASSED: 512g RTX 4050, 96.36% WAC, 80/80 PGNs, 3-Way A/B p=0.0087, Bayesian Move-10 90.0% seed 2026 / 88.33% seed 3030)
- **Next Milestone**: Phase 3 Cycle 3/4 warm-start from `models/ragebait_policy_cycle_2.pt`

## Resume Instructions
If the swarm stalls or restarts:
1. Run `scripts/nudge-swarm.ps1` from `c:\Users\nkris\Downloads\RageBaitChessRL` to wake stalled workers.
2. Read `SWARM_CHECKPOINT.md` and `COST_LEDGER.md` to restore phase state, active roster, and RL Training Cycle count (`2 / 4`).
3. Verify `gate-3-rl-cycle-2` tag/commit and proceed to Phase 3 Cycle 3/4.
