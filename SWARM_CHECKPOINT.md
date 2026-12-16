# SWARM_CHECKPOINT.md — RageBaitChessRL

## Current State
- **Phase**: Phase 0 Complete (`gate-0-research` ready) -> Next: Phase 1 (`@architect`)
- **Target Directory**: `c:\Users\nkris\Downloads\RageBaitChessRL`
- **Active Workers**:
  - `monitor` (Fast, `gemini-4-hydrogen-low`)
  - `supervisor` (Strong, `gemini-4-neon-xhigh`)
  - `budget-cfo` (Fast, `gemini-4-hydrogen-low`)
- **Completed Gates**: `gate-0-research` (PASSED: `artifacts/gate0_audit.json`, `research/RL_PSYCH_MATH.md` v2.0 patched)
- **Next Milestone**: Phase 1 architecture (`@architect`) after `@supervisor` commits `gate-0-research`

## Resume Instructions
If the swarm stalls or restarts:
1. Run `scripts/nudge-swarm.ps1` from `c:\Users\nkris\Downloads\RageBaitChessRL` to wake stalled workers.
2. Read `SWARM_CHECKPOINT.md` and `COST_LEDGER.md` to restore phase state, active roster, and RL Training Cycle count (`0 / 4`).
3. Verify `gate-0-research` tag/commit and proceed to Phase 1 (`@architect`).
