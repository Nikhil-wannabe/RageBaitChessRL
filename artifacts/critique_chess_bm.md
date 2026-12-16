# Phase 1B Adversarial Audit — Endgame, Stalemate & Banter Integrity (`@critic-chess-bm`)

**Verdict:** **APPROVED** (0 P0, 0 P1 remaining after Round 2 re-verification)  
**Target Repo:** `c:\Users\nkris\Downloads\RageBaitChessRL`  
**Contract Reference:** Board #8 (`supervisor`) & #22 (`prog-bm-banter`)  
**Patch Handoff:** Board #34 (`@critic-chess-bm` -> `@prog-bm-banter`) -> Board #37 (`@prog-bm-banter` fix & regression tests)

---

## Executive Summary

Audited `src/config.py`, `src/types.py`, `src/banter.py`, `src/ragebait_agent.py`, and `tests/test_bm_and_banter.py` against all Phase 1B adversarial criteria (endgame BM stalemate/draw safety, post-move eval sign & blunder rejection, hard stop & Shark/Serious/WAC gates, neural tensor/checkpoint invariants, banter trigger rate/dedup/slot integrity, and zero Stockfish process leaks).

- **Round 1 Audit:** Uncovered **1 P0** and **3 P1** defects (plus 3 P2 observations). Assigned exact fixes to `@prog-bm-banter` in #34.
- **Round 2 Re-Verification:** All 4 P0/P1 defects resolved and covered by `test_phase1b_regressions_bm_k_multipv_ply_dedup_and_nonfinite_slots`. All adversarial stress checks passed with **0 stalemates**, **0 repetitions**, **0 slot/tag leaks**, **0 context-breaking fallbacks**, **0 new `stockfish.exe` leaks**, and **25/26 pytest passing** (the lone failure is an environmental laptop-GPU latency jitter `2.534 ms` vs `< 2.0 ms` on untouched `src/policy_net.py`).

---

## Findings Ledger (Round 1 -> Round 2)

### P0 (Critical) — 1 Found, 1 Resolved

| ID | File & Location | Defect (Round 1) | Fix & Round 2 Verification | Status |
|---|---|---|---|---|
| **P0-1** | `src/ragebait_agent.py` (`_select_bm_farm_candidate` & Bongcloud insertion) | Inserting a BM farm move not present in root MultiPV=8 appended past `K_MULTIPV=8` (reproduced `chosen_index=8`, `len(candidates)=9` on `8/P4K1k/Q7/8/8/8/8/8 w - - 0 40`). `src/arena.py:680,728` stores `action_idx=dec.chosen_index` and `src/train_rl.py:216` feeds it into width-8 `evaluate_actions` (OOB `IndexError` risk), while `features`/`safe_mask_arr` omitted the chosen move. | Both BM farm & Bongcloud insertion now cap candidate length to `K_MULTIPV` (replacing slot `K_MULTIPV - 1` when `len(candidates) >= K_MULTIPV`). Checkmating promotions now use `mate_in_to_cp(1)` (`10990`) with `mate_in` propagated, and the dead duplicate `if`/`elif` branch was removed. Verified on T1: `move=a7a8n idx=7/8`. | **RESOLVED** |

### P1 (High) — 3 Found, 3 Resolved

| ID | File & Location | Defect (Round 1) | Fix & Round 2 Verification | Status |
|---|---|---|---|---|
| **P1-1** | `src/ragebait_agent.py` (`_estimate_ply`) | `if board.move_stack: return len(board.move_stack)` ignored `board.fullmove_number`, causing ply on FEN-loaded endgames (`... 0 40`) to drop from `78` to `2` once moves were pushed. This mis-fired `opening_shame` banter and `probe_book.lookup` on Move 41 and broke `ply - self.ply_first_700 <= BM_MAX_PLIES_SINCE_700`. | Updated `_estimate_ply` to `max(len(board.move_stack), fen_ply) if board.move_stack else fen_ply`. Verified `78 -> 80` on FEN endgame and T8 multi-move playthrough (`bm_promotion_farm` -> `mittens_psyop` -> `bm_promotion_farm` -> `checkmate_execution`, 0 `opening_shame`). | **RESOLVED** |
| **P1-2** | `src/banter.py` (`BanterEngine.select_banter`) | When a trigger's 22–25 lines exhausted inside the 40-move dedup window (e.g., 38 quiet `mittens_psyop` moves), Pass 1 fell through to unrestricted `(None, "All", "any")`, leaking 11/38 wildly context-inappropriate lines (`en_passant`, `bongcloud_opening`, `rook_sacrifice`, `style_mate_or_underpromotion`). | Added `_GENERIC_FALLBACK_TRIGGERS = ("mittens_psyop", "clock_disrespect", "inaccuracy_20cp", "passive_retreat", "queen_trap_bait", "blunder_or_comeback")` tiers ahead of unrestricted `(None, ...)`. Verified 40/40 unique lines on 40x `mittens_psyop` (`{'mittens_psyop': 22, 'clock_disrespect': 18}`), 0 move-specific leaks. | **RESOLVED** |
| **P1-3** | `src/banter.py` (`_clean_slot_value`, `_RAW_TAG_PATTERN`) | `cpl_loss=float("inf")` crashed with `OverflowError: cannot convert float infinity to integer`; `think_sec=float("inf")` and non-finite floats in string slots leaked `"inf"`/`"nan"`; bare `"TELL:"` bypassed `_RAW_TAG_PATTERN`. | Guarded non-finite floats (`math.isfinite`) and `"nan"`/`"inf"`/`"-inf"`/`"infinity"` strings, caught `OverflowError`, and broadened `_RAW_TAG_PATTERN` to `\b(?:STYLE_[A-Z0-9_]*|TELL:[A-Za-z0-9_]*)`. Verified 0 crashes & 0 leaks across all 8 slots x 15 adversarial inputs (120/120 clean). | **RESOLVED** |

### P2 (Non-Blocking Observations)

1. **Untouched GPU latency test jitter (`tests/test_policy.py`):** `test_policy_and_value_net_cuda_perf_vram_fp16_and_init_checkpoint` measured `2.873 ms` (Round 1) and `2.534 ms` (Round 2) vs `< 2.0 ms` on RTX 4050 Laptop GPU under concurrent swarm load. `src/policy_net.py` and `models/ragebait_policy_cycle_3.pt` are byte-for-byte untouched (`297,857` actor / `87,010` critic params, `144.19 MB` peak VRAM).
2. **Pre-existing external `stockfish.exe` PID `10088`:** Predates this swarm (`StartTime 17:42:29`). Every test and adversarial run started and ended with only PID `10088` (**0 new processes leaked**).
3. **P0-5 Ratchet vs BM M1-skipping:** Skipping Mate-in-1 (`+10990`) to farm BM sets `v_peak_conf = 10990`; if the opponent escapes forced mate into a non-mate `+1200 cp` position, `ratchet_tripped` (`v_peak_conf - v1 >= 120`) activates `serious_mode` to guarantee conversion. Intentionally preserved untouched to honor `RL_PSYCH_MATH.md` v2.0 P0-5 safety invariants.

---

## Adversarial Audit Checklist & Receipts

### 1. Stalemate, Draw Traps & BM Safety (`src/ragebait_agent.py`)
- **Structural draw verification on every BM candidate:** Verified `sim.is_stalemate()`, `sim.is_insufficient_material()`, `sim.can_claim_fifty_moves()`, `sim.is_repetition(2)`, `sim.can_claim_threefold_repetition()`, and `sim.legal_moves.count() < 1 and not is_mate_now`.
- **Adversarial Stress Suite (real Stockfish, 8000 nodes):**
  - `T1_Q_stalemate_N_safe` (`8/P4K1k/Q7/8/8/8/8/8 w - - 0 40`, where `a7a8=Q` is immediate stalemate and `a7a8=N` is safe): **PASS** -> rejected `a7a8q`, played `a7a8n` (`idx=7/8`, `opp_moves=1`, `stale=False`).
  - `T2_all_promos_stalemate` (`8/R3P3/5K1k/R7/8/8/8/8 w - - 0 40`, where all `e7e8*` promotions stalemate): **PASS** -> rejected all promotions, played `a7a8` (`Ra8`, `opp_moves=1`, `stale=False`).
  - `T3_pawn_push_stalemate` (`k7/8/PK6/8/8/8/4Q3/1R6 w - - 0 40`, where passed pawn push `a6a7` stalemates): **PASS** -> rejected `a6a7`, played `e2e8` (`Qe8#`).
  - `T4-real` (non-checking mate-in-1 trap `8/Pb5k/2q3pp/8/8/3Q4/5PPP/2R1R2K w - - 0 40`, where `a7a8=Q` is non-check and allows Black `...Qxg2#`): **PASS** -> `v1=10970`, rejected `a7a8q`/`a7a8n` (`post_cp < +800`), played `e1e7` (`Re7+`).
  - `T5_promo_blunders_queen` (`4q2k/P5pp/8/8/4Q3/8/5PPP/r2R2K1 w - - 0 40`): **PASS** -> rejected `a7a8*`, played `e4e8` (`Qxe8#`).
  - `T6_black_promo_Q` & `T6_black_promo_N` (`8/4r3/8/8/8/6kP/p7/2B3K1 b - - 0 40`, Black-to-move eval sign check): **PASS** -> played `a2a1q` (`eval=10990`, `chosen_eval=10980`), correctly rejected `a2a1n` where White `Kf1` drops Black below `+800 cp`.
  - `T7_rep_loop` (winning board after `Qe7 Kh8 Qe2 Kg8`): **PASS** -> played `e2g4` (`is_rep2=False`).
  - `T8` & `T8b` & `T8c` & `T11` (multi-move K+Q+Q+P boxing & Mate-in-1 passed-pawn farm playthroughs): **PASS** -> 0 stalemates, 0 repetitions, clean checkmate conversion (`1-0 CHECKMATE`).
  - `T9` Hard Stop & Protection Gates (`2b3k1/P7/6Kp/8/8/8/4R3/8 w - - 0 40`):
    - `bm_promotions_done == 3` -> immediate `Re8#` (**PASS**)
    - `halfmove_clock == 35` -> immediate `Re8#` (**PASS**)
    - `shark_prob == 0.35` -> immediate `Re8#` (**PASS**)
    - `shark_lock == True` -> immediate `Re8#` (**PASS**)
    - `mode == "serious"` / `"pv1"` / `"untrained"` -> immediate `Re8#` (**PASS**)
    - `is_wac == True` -> immediate `Re8#` (**PASS**)
    - `emergency_blitz` (`agent_rem_s=8.0`) -> immediate `Re8#` (**PASS**)
  - `T10_promo_blocked` (`n1b3k1/P7/6Kp/8/8/8/4R3/8 w - - 0 40`): **PASS** -> immediate `Re8#`.

### 2. Model & Tensor Safety
- `D_GLOBAL=32`, `D_CAND=24`, `D_IN=56`, `K_MULTIPV=8` unchanged.
- `models/ragebait_policy_cycle_3.pt` SHA-256 verified: `daa081fa1f994ee6150c5f98319b9cd5188a48217d6e5982de3045ddb670a962`.
- Loads and runs inference cleanly on both `cpu` and `cuda` (`NVIDIA GeForce RTX 4050 Laptop GPU`): `policy=297,857`, `value=87,010`.

### 3. Banter Quality & Leakage
- 506 unique lines loaded (`156` transcript + `350` humiliation), all 14 `HUMILIATION_TRIGGERS` present, 0 unknown `{slot}` keys, 0 `"icbm"`.
- Trigger rate verified in `85–95%` window (`90.5%` on 42-move quiet simulation; `test_high_frequency_banter_rate_and_40_move_dedup` passing).
- 40-move sliding dedup window: 0 repeats across 40+ moves and per-session isolated `_banter_recent_ids` deque.
- Zero `STYLE_`, `TELL:`, `{`, `}`, `None`, `nan`, `inf` leaks in `banter_text` / `banter.text`.

### 4. Final Pytest & Process Leak Receipt
Command: `python -m pytest tests/test_bm_and_banter.py tests/test_probe_banter.py tests/test_policy.py -v`
- `tests/test_bm_and_banter.py`: **6/6 PASSED**
- `tests/test_probe_banter.py`: **6/6 PASSED**
- `tests/test_policy.py`: **13/14 PASSED** (1 environmental laptop-GPU latency failure: `2.534 ms` vs `< 2.0 ms` on untouched `src/policy_net.py`)
- **Total:** **25/26 PASSED** in `9.16s`
- **`stockfish.exe` check:** Before = PID `10088`, After = PID `10088` (**0 new processes leaked**).
