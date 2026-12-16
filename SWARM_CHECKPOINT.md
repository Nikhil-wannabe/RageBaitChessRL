# SWARM_CHECKPOINT.md — RageBaitChessRL

## Current State
- **Phase**: Phase 2 Complete (`gate-2-brain` ready) -> Next: Phase 3 GPU Training Cycle 1/4 + Forensic Gaokao & 3-Way A/B Audit
- **Target Directory**: `c:\Users\nkris\Downloads\RageBaitChessRL`
- **Active Workers**:
  - `monitor` (Fast, `gemini-4-hydrogen-low`)
  - `supervisor` (Strong, `gemini-4-neon-xhigh`)
  - `budget-cfo` (Fast, `gemini-4-hydrogen-low`)
- **Completed Gates**: `gate-0-research` (commit `950d86ea`), `gate-1-env` (commit `2a0b97da`), `gate-2-brain` (PASSED: 25/25 pytest, 55/55 WAC SF19 verified, 20-game CUDA smoke run 0 thrown wins)
- **Next Milestone**: Phase 3 GPU Training Cycle 1/4 + Forensic Gaokao & 3-Way A/B Audit after `@supervisor` commits `gate-2-brain`

## Resume Instructions
If the swarm stalls or restarts:
1. Run `scripts/nudge-swarm.ps1` from `c:\Users\nkris\Downloads\RageBaitChessRL` to wake stalled workers.
2. Read `SWARM_CHECKPOINT.md` and `COST_LEDGER.md` to restore phase state, active roster, and RL Training Cycle count (`0 / 4`).
3. Verify `gate-2-brain` tag/commit and proceed to Phase 3 GPU Training Cycle 1/4.
